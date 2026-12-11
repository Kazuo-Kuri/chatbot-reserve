import unittest
from unittest.mock import patch

from rag_hybrid import INSUFFICIENT
from rag_knowledge_e2 import answer_e2


class E2Tests(unittest.TestCase):
    docs = {"n1": {"kind": "knowledge", "text": "標準ケースは350個。"}}

    def run_answer(self, responses):
        with patch("rag_knowledge_e2.retrieve", return_value=self.docs), patch(
            "rag_knowledge_e2.ask", side_effect=responses
        ) as ask:
            outcome = answer_e2(None, "標準ケースは何個？", "ケース入数", [], [], self.docs)
        return outcome, ask.call_count

    def test_one_generation_and_one_review(self):
        answer = {"status": "answered", "answer": "350個です。", "evidence_ids": ["n1"], "conflict": False}
        outcome, count = self.run_answer([answer, {"valid": True}])
        self.assertEqual(outcome[:2], ("350個です。", "answered"))
        self.assertEqual(count, 2)

    def test_unsupported_number_rejected_without_model_review(self):
        answer = {"status": "answered", "answer": "500個です。", "evidence_ids": ["n1"], "conflict": False}
        outcome, count = self.run_answer([answer])
        self.assertEqual(outcome[0], INSUFFICIENT)
        self.assertEqual(count, 1)

    def test_verifier_preserves_action_safeguard(self):
        answer = {"status": "answered", "answer": "予約を変更しました。", "evidence_ids": ["n1"], "conflict": False}
        outcome, _ = self.run_answer([answer, {"valid": False, "reason": "未実行業務"}])
        self.assertEqual(outcome[0], INSUFFICIENT)
