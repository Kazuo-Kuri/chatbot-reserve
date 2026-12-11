import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from rag_artifacts import build, load_artifacts
from rag_hybrid import CLARIFY, INSUFFICIENT, OUTSIDE, answer_question, choose


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.docs = {"n0": {"kind": "faq", "text": "1000個"},
                     "n1": {"kind": "knowledge", "text": "品目ごと"}}

    def reply(self, **result):
        self.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(result)))])

    def test_statuses_and_invalid_answer(self):
        for status, expected in [
            ("answered", "1,000個"), ("insufficient", INSUFFICIENT),
            ("ambiguous", CLARIFY), ("outside", OUTSIDE), ("invalid", INSUFFICIENT)
        ]:
            with self.subTest(status=status):
                self.reply(status=status, answer="1,000個", evidence_ids=["n0"], conflict=False)
                self.assertEqual(answer_question(self.client, "", "質問", self.docs, True, self.docs)[0], expected)
        for updates in [{"conflict": True}, {"answer": "500個"}, {"evidence_ids": ["missing"]}]:
            payload = {"status": "answered", "answer": "1,000個", "evidence_ids": ["n0"], "conflict": False}
            self.reply(**(payload | updates))
            self.assertEqual(answer_question(self.client, "", "質問", self.docs, True, self.docs)[0], INSUFFICIENT)

    def test_fallback_retains_selected_knowledge(self):
        self.reply(ids=["n1"], sufficient=False)
        selection, sufficient = choose(self.client, "質問", "検索", self.docs)
        self.reply(status="insufficient", conflict=False)
        answer_question(self.client, "", "質問", selection, sufficient, self.docs)
        messages = self.client.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(json.loads(messages[-1]["content"])["documents"], self.docs)

    def test_api_failure_and_malformed_json_fail_safely(self):
        for failure in (RuntimeError("unavailable"),
                        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{"))])):
            self.client.chat.completions.create.side_effect = [failure, failure]
            self.assertEqual(choose(self.client, "質問", "検索", self.docs), ({}, False))
            self.assertEqual(answer_question(self.client, "", "質問", {}, False, self.docs)[0], INSUFFICIENT)

    def test_artifacts_reject_changed_corpus_and_failed_rebuild_preserves_previous(self):
        self.client.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(index=0, embedding=[0.0] * 1536)])
        with tempfile.TemporaryDirectory() as temp:
            v, f = (str(Path(temp) / name) for name in ("rows.npy", "rows.faiss"))
            build(self.client, ["Q A"], v, f)
            load_artifacts(["Q A"], v, f)
            with self.assertRaises(ValueError):
                load_artifacts(["Q B"], v, f)
            self.client.embeddings.create.side_effect = RuntimeError("API down")
            with self.assertRaises(RuntimeError):
                build(self.client, ["Q B"], v, f)
            load_artifacts(["Q A"], v, f)
