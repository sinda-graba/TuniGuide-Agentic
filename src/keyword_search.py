"""
keyword_search.py
-----------------
Recherche par mots-clés, en complément de la recherche par similarité.

La similarité retrouve mal un nom propre situé au milieu d'un long passage
tabulaire (ex. « DJERBA-ZARZIS » dans un passage qui commence par « SOUSSE »).
Ici, chaque mot de la requête présent dans un passage rapporte des points,
d'autant plus qu'il est rare dans le corpus. Le corpus est petit (251 passages) :
un parcours complet suffit.
"""

import math
import re
import unicodedata

from langchain_core.documents import Document

MIN_TERM_LENGTH = 4
MAX_TERM_FREQUENCY = 0.25      # un mot présent dans plus d'un quart des passages est ignoré


def _words(text: str) -> set[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return {w for w in re.findall(r"[a-z0-9]+", text) if len(w) >= MIN_TERM_LENGTH}


def search_keywords(vector_store, query: str, k: int = 3,
                    document_id: str | None = None) -> list[Document]:
    """Retourne au plus k passages partageant au moins deux mots rares avec la requête."""
    data = vector_store.get(include=["documents", "metadatas"])
    corpus = [(text, meta, _words(text))
              for text, meta in zip(data["documents"], data["metadatas"])]
    if not corpus:
        return []

    weights = {}
    for term in _words(query):
        count = sum(term in words for _, _, words in corpus)
        if 0 < count <= max(1, MAX_TERM_FREQUENCY * len(corpus)):
            weights[term] = math.log(1 + len(corpus) / count)

    scored = []
    for position, (text, meta, words) in enumerate(corpus):
        if document_id and meta.get("document_id") != document_id:
            continue
        matched = weights.keys() & words
        if len(matched) >= 2:
            scored.append((sum(weights[t] for t in matched), -position, text, meta))
    scored.sort(reverse=True, key=lambda item: item[:2])
    return [Document(page_content=text, metadata=meta) for _, _, text, meta in scored[:k]]


def passages_containing(vector_store, phrases: tuple, document_id: str) -> list[Document]:
    """Passages d'un document contenant l'une des expressions (espaces ignorés)."""
    data = vector_store.get(include=["documents", "metadatas"])
    wanted = [" ".join(p.split()).lower() for p in phrases]
    return [Document(page_content=text, metadata=meta)
            for text, meta in zip(data["documents"], data["metadatas"])
            if meta.get("document_id") == document_id
            and any(p in " ".join(text.split()).lower() for p in wanted)]
