"""
usage.py
--------
Compte les appels au LLM et les tokens, de la même façon pour le RAG classique
et pour l'agent, et patiente quand le quota par minute de Groq est atteint.
"""

import re
import time

MAX_ATTEMPTS = 5
MAX_WAIT_S = 60          # au-delà (quota journalier), inutile d'attendre


def _retry_delay(error: Exception, attempt: int) -> float | None:
    """Secondes à attendre après une erreur 429, ou None s'il faut abandonner."""
    if getattr(error, "status_code", None) != 429:
        return None
    match = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?",
                      str(error))
    asked = 0.0
    if match:
        hours, minutes, value, unit = match.groups()
        asked = int(hours or 0) * 3600 + int(minutes or 0) * 60
        asked += float(value or 0) / (1000 if unit == "ms" else 1)
    if asked > MAX_WAIT_S:
        return None
    # La fenêtre est d'une minute : on attend de plus en plus longtemps.
    return min(asked + 10 * (attempt + 1), MAX_WAIT_S)


class UsageMeter:
    """Enveloppe un modèle LangChain et cumule l'usage à chaque invoke()."""

    def __init__(self, llm, totals: dict | None = None):
        self._llm = llm
        self.totals = totals if totals is not None else {
            "llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "wait_seconds": 0.0,
        }

    def bind_tools(self, tools, **kwargs):
        return UsageMeter(self._llm.bind_tools(tools, **kwargs), self.totals)

    def invoke(self, messages, *args, **kwargs):
        for attempt in range(MAX_ATTEMPTS):
            try:
                response = self._llm.invoke(messages, *args, **kwargs)
                break
            except Exception as error:
                delay = _retry_delay(error, attempt)
                if delay is None or attempt == MAX_ATTEMPTS - 1:
                    raise
                self.totals["wait_seconds"] += delay
                time.sleep(delay)
        self.totals["llm_calls"] += 1
        usage = getattr(response, "usage_metadata", None) or {}
        self.totals["input_tokens"] += usage.get("input_tokens", 0)
        self.totals["output_tokens"] += usage.get("output_tokens", 0)
        return response
