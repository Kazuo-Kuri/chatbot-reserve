from unittest import TestCase
from unittest.mock import patch

from rag_hybrid import INSUFFICIENT
from rag_knowledge_e2 import answer_e2


class RepairTests(TestCase):
    documents = {
        "n139": {"kind": "knowledge", "text": "充填重量は１３〜１５ｇ。"},
        "n10": {"kind": "knowledge", "text": "別製品の取り扱い。"},
        "r34": {"kind": "faq", "text": "１２桁で入力すると１３桁で表示。"},
    }

    def exercise(self, *responses):
        with patch("rag_knowledge_e2.retrieve", return_value={"n139": self.documents["n139"]}), patch(
            "rag_knowledge_e2.ask", side_effect=responses
        ) as ask:
            answer = answer_e2(None, "仕様は？", "仕様は？", [], [], self.documents)
        return answer, ask.call_args_list

    @staticmethod
    def result(answer, refs=None):
        return {"status": "answered", "answer": answer, "conflict": False,
                "evidence_ids": ["n139"] if refs is None else refs}

    def test_fullwidth_range_and_cited_label(self):
        result, calls = self.exercise(self.result("13～15gです【n139】。"), {"valid": True})
        self.assertEqual(result[0], "13～15gです。")
        self.assertEqual(len(calls), 2)

    def test_repair_removes_unnecessary_uncited_count(self):
        result, calls = self.exercise(self.result("1個あたり13～15gです。"),
                                      self.result("充填重量は13～15gです。"), {"valid": True})
        self.assertEqual(result[0], "充填重量は13～15gです。")
        self.assertEqual(calls[1].args[3]["repair"]["unsupported_values"], ["1"])
        self.assertEqual(len(calls), 3)

    def test_faq_digits_and_unregistered_amount_cannot_pass(self):
        result, _ = self.exercise(self.result("17gです。"),
                                 self.result("12桁で入力します。", ["n139", "r34"]))
        self.assertEqual(result[0], INSUFFICIENT)

    def test_cross_product_numbers_rejected_by_semantic_review(self):
        draft = self.result("別製品も13～15gです。")
        result, calls = self.exercise(draft, {"valid": False, "reason": "対象製品が異なる"},
                                     draft, {"valid": False, "reason": "対象製品が異なる"})
        self.assertEqual(result[0], INSUFFICIENT)
        self.assertEqual(calls[2].args[3]["repair"]["reason"], "対象製品が異なる")

    def test_review_condition_flag_requires_a_corrected_answer(self):
        result, calls = self.exercise(self.result("必ず先に手続きします。"),
                                     {"valid": True, "condition_omission": True, "reason": "空き枠の条件が抜けた"},
                                     self.result("枠が空いている場合は先に手続きします。"),
                                     {"valid": True, "condition_omission": False})
        self.assertIn("枠が空いている場合", result[0])
        self.assertEqual(calls[2].args[3]["repair"]["reason"], "空き枠の条件が抜けた")
        self.assertEqual(len(calls), 4)

    def test_kanji_counter_matches_arabic_evidence(self):
        from rag_knowledge import numbers

        self.assertEqual(numbers("一杯、十二桁、千五百個、二万三千円、三点五kg"),
                         numbers("1杯、12桁、1500個、23000円、3.5kg"))
        self.assertEqual(numbers("一括表示、一般、十分に、一定、一部、一日中"), set())

    def test_unsupported_kanji_quantity_requires_repair(self):
        result, calls = self.exercise(self.result("一杯あたり13～15gです。"),
                                      self.result("充填重量は13～15gです。"), {"valid": True})
        self.assertEqual(result[0], "充填重量は13～15gです。")
        self.assertEqual(calls[1].args[3]["repair"]["unsupported_values"], ["1"])

    def test_partial_answer_requires_independent_review(self):
        draft = self.result("方式にかかわらず専用レイヤーを使います。")
        partial = self.result("充填重量は13～15gです。方式を教えてください。")
        for accepted in (True, False):
            with self.subTest(accepted=accepted):
                result, calls = self.exercise(draft, {"valid": False, "reason": "方式による条件を一般化"},
                                              partial, {"valid": accepted})
                self.assertEqual(result[0], partial["answer"] if accepted else INSUFFICIENT)
                self.assertEqual(calls[2].args[3]["repair"]["reason"], "方式による条件を一般化")
                self.assertEqual(len(calls), 4)
