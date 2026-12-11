import unittest
from decimal import Decimal
from unittest.mock import patch

from rag_knowledge import answer_from_knowledge, evaluate, verified_answer
from rag_hybrid import INSUFFICIENT, OUTSIDE


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.docs = {"n0": {"kind": "knowledge", "text": "原料は数量に1.05を掛ける。"}}
        self.user = {"current": "原料を20kg用意する場合は？"}
        self.raw = {
            "status": "inferred", "conflict": False, "evidence_ids": ["n0"],
            "answer": "必要量は{計算:A}kgです。",
            "calculations": {"A": {"unit": "kg", "expression": {
                "op": "multiply", "args": [{"source": "current", "value": "20"},
                                              {"source": "n0", "value": "1.05"}]}}},
        }

    def test_recomputes_result(self):
        self.assertEqual(verified_answer(self.raw, self.docs, self.user)[0], "必要量は21kgです。")

    def test_rejects_unverified_input(self):
        self.raw["calculations"]["A"]["expression"]["args"][0]["value"] = "30"
        with self.assertRaises(ValueError):
            verified_answer(self.raw, self.docs, self.user)

    def test_rejects_uncited_number(self):
        self.raw["answer"] += " 送料は500円です。"
        with self.assertRaises(ValueError):
            verified_answer(self.raw, self.docs, self.user)

    def test_requires_knowledge(self):
        self.docs["n0"]["kind"] = "faq"
        with self.assertRaises(ValueError):
            verified_answer(self.raw, self.docs, self.user)

    def test_ceil_uses_decimal(self):
        self.assertEqual(evaluate({"op": "ceil", "args": [{"source": "n0", "value": "1.05"}]},
                                  {"n0": {Decimal("1.05")}}), Decimal("2"))

    @patch("rag_knowledge.retrieve", side_effect=TimeoutError)
    @patch("rag_knowledge.ask")
    def test_primary_fallback_during_embedding_failure(self, ask, _):
        ask.side_effect = [self.raw, {"valid": True}]
        answer, status, _ = answer_from_knowledge(None, self.user["current"], "", [], [], self.docs)
        self.assertEqual((answer, status), ("必要量は21kgです。", "inferred"))

    @patch("rag_knowledge.retrieve", return_value={})
    @patch("rag_knowledge.ask")
    def test_review_blocks_unexecuted_action(self, ask, _):
        self.raw.update(status="answered", answer="予約を変更しました。", calculations={})
        ask.side_effect = [self.raw, {"valid": False}]
        self.assertEqual(answer_from_knowledge(None, "予約変更", "", [], [], self.docs)[0], INSUFFICIENT)

    @patch("rag_knowledge.retrieve", return_value={})
    @patch("rag_knowledge.ask", side_effect=[{"status": "outside", "conflict": False}, {"outside": True}])
    def test_outside_fixed_message(self, *_):
        self.assertEqual(answer_from_knowledge(None, "天気", "", [], [], self.docs)[0], OUTSIDE)

    @patch("rag_knowledge.retrieve", return_value={})
    @patch("rag_knowledge.ask", side_effect=[{"status": "outside", "conflict": False}, {"outside": False}])
    def test_scope_disagreement_abstains(self, *_):
        self.assertEqual(answer_from_knowledge(None, "予約変更", "", [], [], self.docs)[0], INSUFFICIENT)

    @patch("rag_knowledge.retrieve", return_value={})
    @patch("rag_knowledge.ask", return_value={"status": "answered", "conflict": True})
    def test_conflict_abstains(self, *_):
        self.assertEqual(answer_from_knowledge(None, "質問", "", [], [], self.docs)[0], INSUFFICIENT)
