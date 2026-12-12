import io
import json
from unittest import TestCase

from e2_evaluation_v2 import evaluate_record, make_diagnostic_sink


class EvaluationTests(TestCase):
    def test_form_and_need_are_independent_and_matrix_uses_ink_axis(self):
        table = {"P": {"green film": ["silver"]}}
        got = evaluate_record("お問い合わせフォームへ", "C", ["unnecessary_referral"], False,
                              [("P", "green film", "green"), ("P", "green film", "silver")], table)
        self.assertTrue(got["form_shown"])
        self.assertFalse(got["referral_needed"])
        self.assertTrue(got["unnecessary_referral"])
        self.assertEqual(got["contradicted_matrix_claims"], [("P", "green film", "green")])
        clarification = evaluate_record("ご希望の品種は？", "A", ["clarification"], False, [], table)
        self.assertFalse(clarification["unnecessary_referral"])

    def test_optional_sink_redacts_question_history_and_answer(self):
        stream = io.StringIO()
        record = make_diagnostic_sink(42, stream, lambda s: s.replace("PRIVATE", "[redacted]"))
        record("input", {"question": "PRIVATE", "history": ["PRIVATE"]})
        record("final", {"answer": "PRIVATE"})
        self.assertNotIn("PRIVATE", stream.getvalue())
        self.assertEqual([json.loads(line)["question_id"] for line in stream.getvalue().splitlines()], [42, 42])
