"""
web_search.py
-------------
Recherche Web pour les informations externes et actualisées (DuckDuckGo via
la bibliothèque ddgs : gratuit, sans clé API).
"""

from ddgs import DDGS
from ddgs.exceptions import DDGSException

MAX_QUERY_CHARS = 200
MAX_SNIPPET_CHARS = 500


def search_web(query: str, max_results: int = 3) -> list[dict]:
    """Retourne [{title, url, snippet}]. Liste vide si aucun résultat."""
    try:
        raw = DDGS(timeout=10).text(query[:MAX_QUERY_CHARS], max_results=max_results)
    except DDGSException as e:
        if "no results" in str(e).lower():
            return []
        raise

    results = []
    for item in raw or []:
        url = item.get("href", "")
        if not url.startswith(("http://", "https://")):
            continue
        results.append({
            "title": item.get("title", url),
            "url": url,
            "snippet": item.get("body", "")[:MAX_SNIPPET_CHARS],
        })
    return results
