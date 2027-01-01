"""
core/test_agent.py
------------------
Tests de l'agent SANS clé Groq, sans embeddings et sans réseau : le LLM, la base
vectorielle et le Web sont simulés. Ils vérifient la mécanique (SQL, graphe,
budget, sources, refus, mémoire), pas la qualité des réponses.

Exécution :
    python core/test_agent.py
"""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

import agent
import keyword_search
import sql_db
from core.rag_service import ask_question

DOC = Document(page_content="Capacité : TOTAL GÉNÉRAL : 230 726 lits.",
               metadata={"document_id": "document_2", "source": "document_2.pdf",
                         "page": 5, "author": "ONTT", "doc_date": "2023", "language": "fr"})


class FakeStore:
    def __init__(self):
        self.calls = []

    def similarity_search(self, **kwargs):
        self.calls.append(kwargs)
        return [DOC]


class ScriptedLLM:
    """Renvoie les messages prévus, dans l'ordre, et mémorise ce qu'il a reçu."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.received = []

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, messages):
        self.received.append(messages)
        return self.replies.pop(0)


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"id-{name}"}])


def say(text):
    return AIMessage(content=text, usage_metadata={
        "input_tokens": 10, "output_tokens": 5, "total_tokens": 15})


OK = '{"ok": true}'


class SqlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sql_db.build_database()

    def test_join_and_aggregation(self):
        result = sql_db.run_select(
            "SELECT d.nom, MIN(h.prix_nuit_tnd) FROM hebergements h "
            "JOIN destinations d ON d.id = h.destination_id WHERE d.nom = 'Djerba'")
        self.assertEqual(result["rows"], [["Djerba", 135.0]])

    def test_writes_and_escapes_are_refused(self):
        for query in ("DELETE FROM activites", "DROP TABLE activites",
                      "UPDATE hebergements SET prix_nuit_tnd = 1",
                      "SELECT 1; DELETE FROM activites", "PRAGMA table_info(activites)",
                      "ATTACH DATABASE '/tmp/x.db' AS x", "SELECT * FROM sqlite_master"):
            with self.subTest(query=query), self.assertRaises(Exception):
                sql_db.run_select(query)
        self.assertEqual(sql_db.run_select("SELECT COUNT(*) FROM activites")["rows"], [[18]])


class AgentTests(unittest.TestCase):
    def test_three_sources_and_cited_only(self):
        llm = ScriptedLLM(
            call("search_documents", query="capacité hôtelière"),
            call("query_database", sql="SELECT nom FROM destinations WHERE region='Sud'"),
            call("search_web", query="météo Djerba"),
            say("Capacité [D1], Djerba [S1], 20 °C [W1]."), say(OK))
        web = [{"title": "Météo", "url": "https://example.org/m", "snippet": "20 °C"}]
        with mock.patch("web_search.search_web", return_value=web):
            result = agent.run_agent("Question ?", FakeStore(), llm)
        self.assertEqual([s["type"] for s in result["sources"]], ["document", "sql", "web"])
        self.assertEqual(result["metrics"]["llm_calls"], 5)
        self.assertEqual([t["step"] for t in result["trace"]], ["tool"] * 3 + ["reflection"])

    def test_refusal_has_no_source(self):
        llm = ScriptedLLM(call("search_documents", query="x"), say("[REFUS] Désolé."), say(OK))
        result = agent.run_agent("Qui a gagné ?", FakeStore(), llm)
        self.assertTrue(result["is_refusal"])
        self.assertEqual(result["sources"], [])
        self.assertNotIn("[REFUS]", result["answer"])

    def test_premature_refusal_is_corrected(self):
        llm = ScriptedLLM(
            call("search_documents", query="x"), say("[REFUS] Désolé."),
            say('{"ok": false, "issue": "les observations répondent"}'), say("230 726 lits [D1]."))
        result = agent.run_agent("Capacité ?", FakeStore(), llm)
        self.assertFalse(result["is_refusal"])
        self.assertEqual(len(result["sources"]), 1)

    def test_prompt_lists_destination_names(self):
        self.assertIn("Djerba, Tozeur", sql_db.schema_description())

    def test_scope_rule_is_in_prompt(self):
        llm = ScriptedLLM(say("[HORS] [REFUS] Hors périmètre."))
        result = agent.run_agent("Qui a gagné la Coupe du monde ?", FakeStore(), llm)
        self.assertIn("PÉRIMÈTRE", llm.received[0][0].content)
        self.assertNotIn("{refusal}", llm.received[0][0].content)
        self.assertTrue(result["is_refusal"])

    def test_history_reaches_llm_without_old_ids(self):
        llm = ScriptedLLM(say("6,5 nuits."), say("6,5 nuits."), say(OK))
        agent.run_agent("Et leur durée de séjour ?", FakeStore(), llm, history=[
            {"role": "user", "content": "Combien de lits à Djerba ?"},
            {"role": "assistant", "content": "53 114 lits [D1]."}])
        contents = [m.content for m in llm.received[0]]
        self.assertIn("Combien de lits à Djerba ?", contents)
        self.assertIn("53 114 lits .", contents)

    def test_reflection_triggers_one_revision(self):
        llm = ScriptedLLM(
            call("search_documents", query="x"), say("Faux [D1]."),
            say('{"ok": false, "issue": "chiffre faux"}'), say("230 726 lits [D1]."))
        result = agent.run_agent("Capacité ?", FakeStore(), llm)
        self.assertEqual(result["answer"], "230 726 lits [D1].")
        self.assertIsInstance(llm.received[-1][-1], HumanMessage)

    def test_iteration_budget(self):
        llm = ScriptedLLM(*[call("search_documents", query="x")
                            for _ in range(agent.MAX_TOOL_ROUNDS + 1)])
        store = FakeStore()
        with self.assertRaises(RuntimeError):
            agent.run_agent("Boucle ?", store, llm)
        # 2 recherches au premier tour (question + requête), puis 1 par tour.
        self.assertEqual(len(store.calls), agent.MAX_TOOL_ROUNDS + 1)

    def test_first_search_covers_whole_corpus(self):
        llm = ScriptedLLM(
            call("search_documents", query="bagages", document_id="document_4"),
            call("search_documents", query="bagages perdus", document_id="document_4"),
            say("Réponse [D1]."), say(OK))
        store = FakeStore()
        agent.run_agent("Mes bagages ne sont pas arrivés ?", store, llm)
        self.assertEqual(store.calls[0]["filter"], {"document_id": "document_4"})
        self.assertEqual(store.calls[1]["query"], "Mes bagages ne sont pas arrivés ?")
        self.assertNotIn("filter", store.calls[1])
        self.assertEqual(store.calls[2]["filter"], {"document_id": "document_4"})
        observations = [m.content for m in llm.received[-2] if m.type == "tool"]
        self.assertNotIn("230 726", observations[1])     # passage non renvoyé deux fois

    def test_documents_only_mode(self):
        llm = ScriptedLLM(call("search_web", query="x"), say("[REFUS] Non."), say(OK))
        with mock.patch("web_search.search_web") as web:
            agent.run_agent("Météo ?", FakeStore(), llm, enabled=("documents",))
        web.assert_not_called()


class NoToolTests(unittest.TestCase):
    def test_answer_without_search_is_forced_to_search(self):
        store = FakeStore()
        llm = ScriptedLLM(say("[REFUS] Aucune information."), say("Réponse [D1]."), say(OK))
        result = agent.run_agent("Quelles activités à Sfax ?", store, llm)
        self.assertTrue(store.calls)
        self.assertFalse(result["is_refusal"])
        self.assertEqual(result["answer"], "Réponse [D1].")
        self.assertEqual(result["trace"][0]["step"], "forced_search")

    def test_out_of_scope_is_not_searched(self):
        store = FakeStore()
        llm = ScriptedLLM(say("[HORS] [REFUS] Désolé."))
        result = agent.run_agent("Qui a gagné la Coupe du monde ?", store, llm)
        self.assertEqual(store.calls, [])
        self.assertEqual(result["metrics"]["llm_calls"], 1)
        self.assertEqual(result["answer"], "Désolé.")


class SafetyAndWeatherTests(unittest.TestCase):
    def test_forgotten_weather_search_is_forced_with_place_from_history(self):
        llm = ScriptedLLM(call("search_documents", query="x"), say("Pas de météo [D1]."),
                          say("18 °C [W1]."), say(OK))
        web = [{"title": "Météo", "url": "https://example.org/m", "snippet": "18 °C"}]
        with mock.patch("web_search.search_web", return_value=web) as search:
            result = agent.run_agent("Et la météo aujourd'hui ?", FakeStore(), llm, history=[
                {"role": "user", "content": "Quelles activités proposez-vous à Sfax ?"}])
        search.assert_called_once_with("météo Sfax aujourd'hui")
        self.assertEqual(result["answer"], "18 °C [W1].")

    def test_zone_advice_is_added_for_safety_questions(self):
        path = ROOT / "data/processed/chunks/document_4_chunks.json"
        chunks = json.loads(path.read_text(encoding="utf-8"))
        found = keyword_search.passages_containing(
            RealChunks(chunks), agent.ZONE_ADVICE, "document_4")
        text = " ".join(d.page_content for d in found)
        self.assertIn("formellement déconseillée", text)
        self.assertIn("Sud-Ouest", text)

    def test_climate_page_is_flagged(self):
        llm = ScriptedLLM(call("search_web", query="météo Tozeur"), say("Moyennes [W1]."), say(OK))
        web = [{"title": "Climate Tozeur", "url": "https://en.climate-data.org/x", "snippet": "16 °C"}]
        with mock.patch("web_search.search_web", return_value=web):
            agent.run_agent("Météo à Tozeur ?", FakeStore(), llm)
        observation = llm.received[1][-1].content
        self.assertIn("moyennes climatiques", observation)


class RealChunks:
    def __init__(self, chunks):
        self.chunks = chunks

    def get(self, include):
        return {"documents": [c["content"] for c in self.chunks],
                "metadatas": [c["metadata"] for c in self.chunks]}


class KeywordSearchTests(unittest.TestCase):
    """Sur les vrais passages du dépôt, sans embeddings."""

    @classmethod
    def setUpClass(cls):
        chunks = []
        for path in sorted((ROOT / "data" / "processed" / "chunks").glob("*.json")):
            chunks += json.loads(path.read_text(encoding="utf-8"))
        cls.store = mock.Mock()
        cls.store.get.return_value = {"documents": [c["content"] for c in chunks],
                                      "metadatas": [c["metadata"] for c in chunks]}

    def test_finds_djerba_capacity(self):
        for query in ("Combien de lits compte Djerba-Zarzis en 2023 et quelles activités "
                      "y sont proposées", "Djerba-Zarzis lits 2023"):
            with self.subTest(query=query):
                found = keyword_search.search_keywords(self.store, query)
                self.assertTrue(any("53 114" in d.page_content for d in found))


class RateLimited(Exception):
    status_code = 429


class QuotaTests(unittest.TestCase):
    def test_waits_then_retries(self):
        class Flaky(ScriptedLLM):
            def invoke(self, messages):
                reply = self.replies.pop(0)
                if isinstance(reply, Exception):
                    raise reply
                return reply

        llm = Flaky(RateLimited("Please try again in 495ms."), say("ok"))
        with mock.patch("usage.time.sleep") as sleep:
            meter = agent.UsageMeter(llm)
            self.assertEqual(meter.invoke([]).content, "ok")
        sleep.assert_called_once()
        self.assertGreater(meter.totals["wait_seconds"], 10)

    def test_daily_quota_is_not_awaited(self):
        llm = mock.Mock()
        llm.invoke.side_effect = RateLimited("Please try again in 1h2m3s.")
        with self.assertRaises(RateLimited):
            agent.UsageMeter(llm).invoke([])
        self.assertEqual(llm.invoke.call_count, 1)

    def test_fallback_is_reported(self):
        llm = mock.Mock()
        llm.bind_tools.return_value.invoke.side_effect = RateLimited("try again in 2h0s")
        llm.invoke.return_value = say("230 726 lits.")
        store = mock.Mock()
        store.similarity_search.return_value = [DOC]
        with self.assertLogs("tuniguide", "ERROR"):
            result = ask_question("Capacité ?", store, llm, mode="agent")
        self.assertEqual(result["fallback"], "quota Groq atteint")


class FollowUpTests(unittest.TestCase):
    def test_empty_sql_result_suggests_names(self):
        tool = agent.build_tools(FakeStore(), agent.Collector(), ("sql",), "q")[0]
        out = tool.invoke({"sql": "SELECT * FROM destinations WHERE nom='Djerba-Zarzis'"})
        self.assertIn("Djerba, Tozeur", out)

    def test_only_cited_sources_with_any_brackets(self):
        class TwoDocs(FakeStore):
            def similarity_search(self, **kwargs):
                return [DOC, Document(page_content="autre", metadata={**DOC.metadata, "page": 14})]

        for answer in ("53 114 lits 【D1†page 5】.", "53 114 lits [D1 page 5 2023]."):
            llm = ScriptedLLM(call("search_documents", query="x"), say(answer), say(OK))
            result = agent.run_agent("Lits ?", TwoDocs(), llm)
            self.assertEqual([s["id"] for s in result["sources"]], ["D1"])


class ServiceTests(unittest.TestCase):
    def test_contract(self):
        llm = ScriptedLLM(call("search_documents", query="x", document_id="document_2"),
                          say("230 726 lits [D1]."), say(OK))
        with mock.patch("core.rag_service._log_trace"):
            result = ask_question("Capacité ?", FakeStore(), llm, mode="agent")
        self.assertTrue(result["success"])
        required = {"document", "short", "page", "author", "date", "language",
                    "document_id", "source_file"}
        self.assertLessEqual(required, set(result["sources"][0]))

    def test_fallback_to_classic_rag(self):
        class Broken(ScriptedLLM):
            def bind_tools(self, tools, **kwargs):
                raise NotImplementedError

        store = mock.Mock()
        store.similarity_search.return_value = [DOC]
        with self.assertLogs("tuniguide", "ERROR"):
            result = ask_question("Capacité ?", store, Broken(say("230 726 lits.")), mode="agent")
        self.assertTrue(result["success"])
        self.assertNotIn("trace", result)


if __name__ == "__main__":
    unittest.main()
