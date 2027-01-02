# TuniGuide 🌍

**Assistant Agentic RAG multi-sources pour le tourisme en Tunisie**

Projet universitaire (module Prompt Engineering & Agentic IA, 5ème année Génie Informatique DS) — *évolution d'un assistant RAG sur le tourisme en Tunisie vers un système Agentic RAG multi-sources (documents, SQL, Web).*

📄 **[Rapport du projet (PDF)](rapport/Rapport_TuniGuide.pdf)**

---

## Présentation

TuniGuide est un assistant conversationnel sur le tourisme en Tunisie. Il combine des **documents PDF officiels**, une **base SQL** de démonstration et la **recherche Web**, cite ses sources (page, table ou URL) et refuse d'inventer.

L'assistant répond en **français ou en anglais** selon la langue de la question.

---

## Architecture technique

Agent unique (LangGraph) disposant de trois sources. Ce choix limite le nombre d'appels
au LLM par rapport à une architecture multi-agent avec orchestrateur.

```mermaid
flowchart LR
    Q[Question + historique] --> A[Agent LLM]
    A -->|appel d'outil| T[Outils]
    T -->|observations| A
    T --- D[(Documents<br>ChromaDB)]
    T --- S[(SQL<br>lecture seule)]
    T --- W[Web]
    A -->|brouillon| R[Reflection]
    R -->|correction, 1 fois| A
    R -->|validé| F[Réponse + sources + traces]
    A -->|refus ou sans outil| F
```

| Aspect | Mise en œuvre |
|---|---|
| Outils | `search_documents`, `query_database`, `search_web` (`src/agent.py`) |
| Budget | 4 tours d'outils au maximum, une seule correction |
| Mémoire | 6 derniers messages, tronqués |
| Garde-fous | SQL en lecture seule, contenu Web traité comme non fiable, questions tronquées, refus sans source |
| Traçabilité | `logs/agent_trace.jsonl` et panneau « Étapes de l'agent » |
| Repli | RAG classique si l'agent échoue (`TUNIGUIDE_MODE=rag` pour le forcer) |

La base SQL (`data/sql/`) contient trois tables reliées par clés étrangères : `destinations`,
`hebergements`, `activites`. **Ses données sont fictives.** La recréer : `python src/sql_db.py`.

25 tests automatiques, sans clé API : `python core/test_agent.py`. Comparatif RAG / Agentic RAG :
`python src/compare_agentic.py` (résultats dans `data/processed/comparison/`).

**Stack :**

| Composant | Technologie | Version |
|---|---|---|
| Interface | Streamlit | 1.68.0 |
| Orchestration | LangChain + LangGraph | 1.7.0 / 1.3.6 |
| Embeddings | paraphrase-multilingual-MiniLM-L12-v2 | — |
| Base vectorielle | ChromaDB (persistant) | 1.5.9 |
| LLM | openai/gpt-oss-120b via Groq | — |
| Extraction PDF | PyMuPDF | 2.2 |
| Python | 3.11.9 | — |

---

## Corpus documentaire

| # | Document | Institution | Langue | Année | Chunks |
|---|---|---|---|---|---|
| 1 | Tunisia 2024 – Guide for Tour Operators, Travel Agents, and Tourists | Carthage Group | Anglais | 2024 | 118 |
| 2 | Le tourisme tunisien en chiffres – Extrait 2023 | ONTT | Français | 2023 | 38 |
| 3 | Catalogue Nature – Discover Tunisia | ONTT | Français | 2016 | 41 |
| 4 | Conseils aux voyageurs – Tunisie | Ministère de l'Europe et des Affaires étrangères (France) | Français | 2026 | 54 |
| | **Total** | | | | **251** |

---

## Installation

### 1. Cloner ou télécharger le projet

```bash
git clone https://github.com/sinda-graba/TuniGuide-Agentic.git
cd TuniGuide-Agentic
```

### 2. Créer l'environnement virtuel

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Installer les dépendances

```powershell
pip install -r requirements.txt
```

### 4. Configurer la clé API Groq

Copier `.env.example` en `.env` et renseigner la clé :

```powershell
copy .env.example .env
```

Éditer `.env` :

```
GROQ_API_KEY=votre_cle_api_groq
```

Obtenir une clé gratuite sur [console.groq.com](https://console.groq.com).

### 5. Construire la base documentaire

La base vectorielle n'est pas versionnée. À exécuter une fois après le clonage :

```powershell
python src/vector_store.py      # document 1
python src/ingest_doc2.py
python src/ingest_doc3.py
python src/ingest_doc4.py       # total attendu : 251 chunks
```

La base SQL est fournie (`data/sql/tuniguide.db`).

---

## Lancement

```powershell
python -m streamlit run app.py
```

L'application s'ouvre automatiquement sur `http://localhost:8501`.

**Premier lancement :** le modèle d'embeddings (~450 Mo) est téléchargé depuis Hugging Face et mis en cache. Les lancements suivants sont instantanés.

---

## Structure du projet

```
TuniGuide/
│
├── app.py                        ← Point d'entrée Streamlit
├── requirements.txt
├── .env                          ← Clé API (ne pas versionner)
├── .env.example                  ← Modèle de configuration
├── .gitignore
├── test_installation.py
│
├── rapport/                      ← Rapport du projet (PDF)
│
├── core/
│   ├── rag_service.py            ← Service d'intégration agent / RAG ↔ Streamlit
│   ├── test_agent.py             ← Tests de l'agent (sans clé API)
│   └── test_rag_service.py       ← Tests du service (clé Groq requise)
│
├── ui/
│   ├── styles.py                 ← Styles CSS (palette Tunisie)
│   ├── components.py             ← Composants réutilisables
│   └── sidebar.py                ← Barre latérale
│
├── src/                          ← Agent, outils et pipeline documentaire
│   ├── agent.py                  ← Agent LangGraph, outils, reflection, mémoire
│   ├── sql_db.py                 ← Base SQL en lecture seule
│   ├── web_search.py             ← Recherche Web
│   ├── keyword_search.py         ← Recherche par mots-clés (complément)
│   ├── usage.py                  ← Comptage des tokens, attente du quota
│   ├── compare_agentic.py        ← Comparatif RAG / Agentic RAG
│   ├── rag_chain.py              ← Chaîne RAG (prompt, retrieval, LLM)
│   ├── vector_store.py           ← Accès ChromaDB
│   ├── embeddings.py             ← Modèle d'embeddings
│   ├── loader.py                 ← Extraction doc 1
│   ├── cleaner.py                ← Nettoyage doc 1
│   ├── chunker.py                ← Chunking doc 1
│   ├── extract_doc2.py           ← Extraction doc 2
│   ├── cleaner_doc2.py           ← Nettoyage doc 2
│   ├── table_formatter.py        ← Conversion tableaux → narratif (doc 2)
│   ├── chunker_doc2.py           ← Chunking doc 2
│   ├── extract_doc3.py           ← Extraction doc 3
│   ├── cleaner_doc3.py           ← Nettoyage doc 3
│   ├── chunker_doc3.py           ← Chunking doc 3
│   ├── extract_doc4.py           ← Extraction doc 4
│   ├── cleaner_doc4.py           ← Nettoyage doc 4
│   ├── chunker_doc4.py           ← Chunking doc 4
│   ├── ingest_doc2.py            ← Ingestion doc 2 dans ChromaDB
│   ├── ingest_doc3.py            ← Ingestion doc 3 dans ChromaDB
│   ├── ingest_doc4.py            ← Ingestion doc 4 dans ChromaDB
│   ├── quality_check_doc2.py     ← Contrôle qualité doc 2
│   ├── quality_check_doc3.py     ← Contrôle qualité doc 3
│   ├── quality_check_doc4.py     ← Contrôle qualité doc 4
│   ├── extract_images.py         ← Extraction images PDF
│   ├── evaluate_rag.py           ← Évaluation RAG (19 questions)
│   └── evaluate_doc4.py          ← Évaluation spécifique doc 4 (17 questions)
│
├── data/
│   ├── sql/                      ← schema.sql, seed.sql, tuniguide.db
│   ├── raw/                      ← PDF originaux (ne pas modifier)
│   └── processed/
│       ├── chunks/               ← JSON des chunks par document
│       ├── images/               ← Images extraites (formulaire PIR doc1)
│       └── comparison/           ← Résultats du comparatif RAG / Agentic RAG
│
└── vectorstore/                  ← Base ChromaDB persistante (251 chunks)
```

---

## Réingestion des documents

Pour réingérer un document après modification :

```powershell
# Document 2
python src/chunker_doc2.py
python src/ingest_doc2.py

# Document 3
python src/chunker_doc3.py
python src/ingest_doc3.py

# Document 4
python src/chunker_doc4.py
python src/ingest_doc4.py
```

> ⚠️ Ne jamais supprimer le dossier `vectorstore/` manuellement.
> Les scripts `ingest_*.py` suppriment uniquement les anciens chunks du document concerné avant réingestion.

---

## Évaluation

`evaluate_rag.py` et `evaluate_doc4.py` mesurent le **RAG classique seul**. La comparaison avec
l'agent se fait avec `compare_agentic.py`.

Lancer l'évaluation complète (19 questions, 4 documents) :

```powershell
python src/evaluate_rag.py
```

Lancer l'évaluation spécifique au document 4 (17 questions) :

```powershell
python src/evaluate_doc4.py
```

### Résultats d'évaluation du RAG classique (corpus complet)

| Métrique | Score |
|---|---|
| Retrieval (document correct) | 16/16 — 100% |
| Retrieval (page correcte) | 15/15 — 100% |
| Conformité de langue | 100% |
| Score moyen mots-clés | 85% |
| Refus hors corpus | 1/2* |

*E09 (taux de change) : limite documentée du modèle LLM.

### Résultats évaluation document 4

| Métrique | Score |
|---|---|
| Document 4 récupéré | 14/16 — 88% |
| Valeurs clés présentes | 10/16 — 62% |
| Conformité langue | 16/17 — 94% |
| Refus hors corpus | 1/1 — 100% |

---

## Comparatif RAG classique / Agentic RAG

Neuf questions de mémoire, SQL, Web, multi-sources et garde-fous, une exécution chacune, notées à la main :

| Moyenne sur 9 questions | RAG classique | Agent, documents seuls | Agent complet |
|---|---|---|---|
| Questions résolues | 3,5 / 9 | 5,5 / 9 | 8,5 / 9 |
| Temps moyen | 11,8 s | 55,3 s | 38,9 s |
| Appels au LLM | 1,0 | 4,2 | 3,6 |
| Tokens d'entrée | 2 572 | 12 280 | 9 335 |

Sur cinq questions purement documentaires (E01 à E05), l'agent n'améliore pas l'exactitude et coûte plus cher.
Les temps incluent les attentes liées au quota Groq. Détail et limites dans le [rapport](rapport/Rapport_TuniGuide.pdf).

---

## Limites connues

1. **Notation horaire ambiguë (doc1, page 9)** : le document source indique `12:00 a.m.` pour le check-out — notation potentiellement incorrecte dans le document original.
2. **Corpus limité** : 4 documents couvrent la pratique touristique, les statistiques, la nature et la sécurité. Le RAG classique refuse les questions sur les prix, la météo ou les vols ; l'agent consulte la base de démonstration ou le Web.
3. **Documents datés** : doc3 date de 2016, doc2 de 2023. Les données peuvent avoir évolué. L'assistant cite les sources avec leur date.
4. **Règles spécifiques aux Français (doc4)** : certaines formalités (CNI, double nationalité franco-tunisienne) concernent uniquement les ressortissants français — distinction conservée dans les chunks.
5. **Quota Groq gratuit** : l'agent fait plusieurs appels par question ; il attend puis réessaie,
   et un bandeau signale un éventuel repli sur le RAG classique.
6. **Recherche dans les tableaux (doc2)** : la similarité seule manque certains chiffres régionaux
   (ex. lits à Djerba-Zarzis). L'agent ajoute une recherche par mots-clés, pas le RAG classique.
7. **Réponses variables** : le choix des outils par le LLM peut rester incomplet sur une question composée.
8. **Données SQL fictives** : hébergements, activités et tarifs de démonstration.

---

## Auteur
Sinda Graba

Projet universitaire — 2026/2027
