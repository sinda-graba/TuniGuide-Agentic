"""
core/rag_service.py
-------------------
Service d'intégration entre l'interface Streamlit et le système RAG.

Ce module est le seul point de contact entre Streamlit et src/.
Il réutilise sans modification :
  - src/rag_chain.py  : build_rag(), ask()
  - src/vector_store.py : get_vector_store()
  - src/embeddings.py : get_embedding_model()

Il expose deux fonctions publiques :
  - initialize_rag()           : initialise les ressources RAG une seule fois.
  - ask_question(q, vs, llm)   : pose une question et retourne un dict structuré.

Format de retour de ask_question() :
{
    "success":    bool,
    "answer":     str,
    "sources":    list[dict],   # [{document, page, author, date, language}]
    "is_refusal": bool,
    "error":      str | None,
}
"""

import json
import logging
import os
import sys
import re
from datetime import datetime
from pathlib import Path

# ── Ajout de src/ au chemin d'importation ────────────────────────────────────
# Tous les scripts RAG (rag_chain.py, vector_store.py, embeddings.py) se
# trouvent dans src/ et s'importent entre eux par nom court.
# On ajoute src/ au début du path avant tout import pour que Python
# les trouve quel que soit le répertoire de lancement.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from rag_chain import build_rag, ask            # noqa: E402
from agent import run_agent                     # noqa: E402

logger = logging.getLogger("tuniguide")
_TRACE_PATH = Path(__file__).resolve().parent.parent / "logs" / "agent_trace.jsonl"


# ── Catalogue des documents (métadonnées fixes pour l'affichage) ─────────────
# Ces informations sont affichées dans la sidebar et dans les sources.
# Elles correspondent aux métadonnées stockées dans ChromaDB.
DOCUMENT_CATALOG = {
    "document_1_tunisia_guide": {
        "title":    "Tunisia 2024 – Guide for Tour Operators, Travel Agents, and Tourists",
        "short":    "Tunisia Guide 2024",
        "author":   "Carthage Group",
        "date":     "2024",
        "language": "Anglais",
        "chunks":   118,
    },
    "document_2": {
        "title":    "Le tourisme tunisien en chiffres – Extrait 2023",
        "short":    "Tourisme en Chiffres 2023",
        "author":   "Office National du Tourisme Tunisien (ONTT)",
        "date":     "2023",
        "language": "Français",
        "chunks":   38,
    },
    "document_3": {
        "title":    "Catalogue Nature – Discover Tunisia",
        "short":    "Catalogue Nature 2016",
        "author":   "Office National du Tourisme Tunisien (ONTT)",
        "date":     "2016",
        "language": "Français",
        "chunks":   41,
    },
    "document_4": {
        "title":    "Conseils aux voyageurs – Tunisie",
        "short":    "Conseils Voyageurs 2026",
        "author":   "Ministère de l'Europe et des Affaires étrangères (France)",
        "date":     "2026",
        "language": "Français",
        "chunks":   54,  # mis à jour après ingestion
    },
}

# ── Phrases de détection de refus ────────────────────────────────────────────
# Le LLM utilise différentes formulations selon la langue de la question.
# On détecte un refus si l'une de ces phrases apparaît dans la réponse.
# La liste couvre les formulations observées lors des tests d'évaluation.
_REFUSAL_PATTERNS = re.compile(
    r"(ne contiennent pas|pas d.information|aucune information"
    r"|not contain|not available|do not contain|do not give"
    r"|i don.t have|i do not have|documents do not"
    r"|not provided|no information"
    r"|i.m sorry|je suis désolé"
    r"|i can.t answer|cannot answer|unable to answer"
    r"|i.m unable|je ne peux pas répondre"
    r"|absent du corpus|hors corpus"
    r"|the (available |provided )?documents (do not|don.t|cannot)"
    r"|les documents (disponibles |fournis )?(ne contien|n.ont pas))",
    re.IGNORECASE | re.DOTALL,
)


def _is_refusal(answer: str) -> bool:
    """
    Détermine si la réponse est un refus (information absente du corpus).

    Basé sur les formulations réelles observées lors des tests RAG.
    Ne repose pas sur un seul mot-clé mais sur des patterns complets.
    """
    return bool(_REFUSAL_PATTERNS.search(answer))


def _extract_sources(chunks: list) -> list[dict]:
    """
    Extrait les métadonnées des sources depuis les chunks récupérés.

    Déduplique par (source, page) pour éviter les répétitions.
    Enrichit les métadonnées avec le catalogue documentaire.

    Retourne une liste de dicts triée par document puis par page.
    """
    seen    = set()
    sources = []

    for doc in chunks:
        if not hasattr(doc, "metadata"):
            continue

        meta   = doc.metadata
        source = meta.get("source", "")
        page   = meta.get("page", "?")
        doc_id = meta.get("document_id", "")

        key = f"{source}|{page}"
        if key in seen:
            continue
        seen.add(key)

        # Enrichir avec le catalogue
        catalog_entry = DOCUMENT_CATALOG.get(doc_id, {})

        sources.append({
            "document":    catalog_entry.get("title", source),
            "short":       catalog_entry.get("short", source),
            "type":        "document",
            "page":        page,
            "author":      meta.get("author") or catalog_entry.get("author", ""),
            "date":        meta.get("doc_date") or catalog_entry.get("date", ""),
            "language":    meta.get("language") or catalog_entry.get("language", ""),
            "document_id": doc_id,
            "source_file": source,
        })

    # Tri : d'abord par document_id, puis par numéro de page
    sources.sort(key=lambda s: (s["document_id"], s["page"] if isinstance(s["page"], int) else 0))
    return sources


def _enrich_agent_sources(sources: list[dict]) -> list[dict]:
    """Ajoute à chaque source les clés attendues par l'interface et les tests."""
    enriched = []
    for s in sources:
        if s["type"] == "document":
            entry = DOCUMENT_CATALOG.get(s["document_id"], {})
            base = {"document": entry.get("title", s["source_file"]),
                    "short": entry.get("short", s["source_file"])}
        elif s["type"] == "sql":
            tables = ", ".join(s.get("tables", [])) or "?"
            base = {"document": f"Base de démonstration (tables : {tables})",
                    "short": "Base SQL", "author": "Données fictives",
                    "date": "", "language": ""}
        else:
            base = {"document": s.get("title", s["url"]), "short": "Web",
                    "author": "", "date": "", "language": ""}
        enriched.append({**s, **base})
    return enriched


def _log_trace(question: str, result: dict) -> None:
    """Journalise les actions de l'agent (une ligne JSON par question)."""
    try:
        _TRACE_PATH.parent.mkdir(exist_ok=True)
        record = {"time": datetime.now().isoformat(timespec="seconds"), "question": question,
                  "metrics": result["metrics"], "trace": result["trace"],
                  "is_refusal": result["is_refusal"]}
        with open(_TRACE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("Journal des traces non écrit.")


# ── Fonctions publiques ───────────────────────────────────────────────────────

def initialize_rag():
    """
    Initialise les composants RAG et les retourne.

    Charge le modèle d'embeddings (450 Mo), la collection ChromaDB
    et le LLM Groq. Cette opération est lente (~10 s) et ne doit
    être appelée qu'une seule fois par session.

    Dans Streamlit, envelopper l'appel avec @st.cache_resource :

        @st.cache_resource
        def get_rag_components():
            return initialize_rag()

    Retourne : (vector_store, llm)
    Lève     : ValueError si GROQ_API_KEY est absente
               RuntimeError si ChromaDB ou le modèle ne se chargent pas
    """
    try:
        vs, llm = build_rag()
        return vs, llm
    except ValueError as e:
        raise ValueError(f"Configuration manquante : {e}") from e
    except Exception as e:
        raise RuntimeError(f"Échec de l'initialisation RAG : {e}") from e


def ask_question(question: str, vector_store, llm,
                 history: list | None = None, mode: str | None = None) -> dict:
    """
    Pose une question au système RAG et retourne un résultat structuré.

    Paramètres :
      question     : la question de l'utilisateur (fr ou en)
      vector_store : la base ChromaDB initialisée
      llm          : le LLM Groq initialisé
      history      : messages précédents [{role, content}] (mémoire de l'agent)
      mode         : "agent" (défaut) ou "rag" ; sinon variable TUNIGUIDE_MODE

    Retourne (en mode agent s'ajoutent les clés "trace" et "metrics") :
    {
        "success":    bool,          # False si erreur technique
        "answer":     str,           # texte de la réponse
        "sources":    list[dict],    # sources structurées (vide si refus)
        "is_refusal": bool,          # True si information absente du corpus
        "error":      str | None,    # message d'erreur lisible (si success=False)
    }

    Les sources sont vides pour les refus : citer une source sur un refus
    serait incohérent (règle documentée dans le prompt RAG).
    """
    # Validation de la question
    if not question or not question.strip():
        return {
            "success":    False,
            "answer":     "",
            "sources":    [],
            "is_refusal": False,
            "error":      "La question ne peut pas être vide.",
        }

    question = question.strip()

    # Appel à l'agent ; en cas d'échec, repli sur le RAG classique
    fallback = None
    mode = mode or os.getenv("TUNIGUIDE_MODE", "agent")
    if mode == "agent" and llm is not None:
        try:
            result = run_agent(question, vector_store, llm, history=history)
            if result["answer"]:
                _log_trace(question, result)
                return {
                    "success":    True,
                    "answer":     result["answer"],
                    "sources":    _enrich_agent_sources(result["sources"]),
                    "is_refusal": result["is_refusal"],
                    "error":      None,
                    "trace":      result["trace"],
                    "metrics":    result["metrics"],
                }
        except Exception as e:
            logger.exception("Échec de l'agent, repli sur le RAG classique.")
            fallback = ("quota Groq atteint" if getattr(e, "status_code", None) == 429
                        else "erreur de l'agent")

    # Appel au RAG
    try:
        raw = ask(question, vector_store, llm, verbose=False)
    except ConnectionError:
        return {
            "success":    False,
            "answer":     "",
            "sources":    [],
            "is_refusal": False,
            "error":      "Impossible de joindre le service LLM. Vérifiez votre connexion.",
        }
    except Exception as e:
        # On ne propage jamais les détails techniques à l'interface
        error_msg = str(e)
        if "api_key" in error_msg.lower() or "authentication" in error_msg.lower():
            user_msg = "Erreur d'authentification Groq. Vérifiez la clé API dans .env."
        elif "rate" in error_msg.lower() or "429" in error_msg:
            user_msg = "Quota Groq dépassé. Veuillez réessayer dans quelques instants."
        elif "chroma" in error_msg.lower() or "collection" in error_msg.lower():
            user_msg = "Erreur d'accès à la base documentaire. Vérifiez vectorstore/."
        else:
            user_msg = "Une erreur inattendue s'est produite. Veuillez réessayer."

        return {
            "success":    False,
            "answer":     "",
            "sources":    [],
            "is_refusal": False,
            "error":      user_msg,
        }

    # Extraction de la réponse
    answer = raw.get("answer", "").strip()
    chunks = raw.get("chunks", [])

    if not answer:
        return {
            "success":    False,
            "answer":     "",
            "sources":    [],
            "is_refusal": False,
            "error":      "La réponse reçue est vide. Veuillez réessayer.",
        }

    # Détection du refus
    refusal = _is_refusal(answer)

    # Extraction des sources
    # Les sources sont vides si c'est un refus (cohérence avec le prompt)
    sources = [] if refusal else _extract_sources(chunks)

    return {
        "success":    True,
        "answer":     answer,
        "sources":    sources,
        "is_refusal": refusal,
        "error":      None,
        **({"fallback": fallback} if fallback else {}),
    }
