from unittest import TestCase
from unittest.mock import patch

from expand_reserve_query import remember_reserve_resolution, understand_reserve_query
from product_film_matcher import ProductFilmMatcher
from rag_knowledge_e2 import answer_e2


class ReserveMatrixTests(TestCase):
    def setUp(self):
        self.matcher = ProductFilmMatcher()

    def test_explicit_filters_are_exact_and_negative_results_are_kept(self):
        evidence = self.matcher.select_evidence(dict(
            source="matrix", products=["VFR型"], films=["クラフト包材"], colors=["ゴールド"]
        ))
        self.assertEqual(evidence["rows"], {"VFR型": {}})
        self.assertIsNone(self.matcher.select_evidence(dict(
            source="matrix", products=["架空の製品"], films=[], colors=[]
        )))

    @patch("rag_hybrid.ask")
    def test_shared_intent_receives_only_user_history(self, ask):
        ask.return_value = dict(query="ゴールド印刷が可能な外装", source="matrix",
                                products=[], films=[], colors=["ゴールド"], history_ids=[0])
        query, evidence, relevant = understand_reserve_query(None, "どのような外装にできますか？", [
            {"role":"user","content":"ゴールド印刷できますか？"},
            {"role":"assistant","content":"この文は業務根拠ではない。"},
        ], self.matcher)
        self.assertEqual(query, "ゴールド印刷が可能な外装")
        self.assertEqual(ask.call_args.args[3]["history"], [{"id": 0, "text": "ゴールド印刷できますか？"}])
        self.assertEqual(relevant, [{"role": "user", "content": "ゴールド印刷できますか？"}])
        self.assertTrue(all(colors == ["ゴールド"] for films in evidence["rows"].values()
                            for colors in films.values()))

    @patch("rag_hybrid.ask", return_value={"source":"knowledge","query":"クラフト包材の材質","history_ids":[]})
    def test_material_question_does_not_receive_matrix(self, _):
        self.assertEqual(understand_reserve_query(None, "クラフトの材質は？", [], self.matcher),
                         ("クラフトの材質は？", None, []))

    @patch("rag_knowledge_e2.retrieve")
    @patch("rag_knowledge_e2.ask")
    def test_matrix_only_requires_matrix_citation_and_model_review(self, ask, retrieval):
        evidence = self.matcher.select_evidence(dict(
            source="matrix", products=["VFR型"], films=["クラフト包材"], colors=["ゴールド"]
        ))
        result = dict(status="answered", answer="対応していません。", conflict=False,
                      evidence_ids=["matrix"])
        ask.side_effect = [result, {"valid":True}, result, {"valid":False}]
        self.assertEqual(answer_e2(None,"質問","質問",[],[],{},matrix=evidence)[0], "対応していません。")
        self.assertIn("一致する組み合わせはありません", answer_e2(None,"質問","質問",[],[],{},matrix=evidence)[0])
        retrieval.assert_not_called()

    @patch("rag_knowledge_e2.ask")
    def test_rejected_positive_list_uses_registered_rows(self, ask):
        evidence = self.matcher.select_evidence(dict(
            source="matrix", products=["X型"], films=[], colors=["ゴールド"]
        ))
        ask.return_value = {"status": "answered", "answer": "未確認の説明", "evidence_ids": []}
        answer, status, refs = answer_e2(None, "外装は？", "外装は？", [], [], {}, matrix=evidence)
        self.assertEqual(status, "answered")
        self.assertEqual(set(refs), {"matrix"})
        for film in evidence["rows"]["X型"]:
            self.assertIn(film, answer)
        self.assertNotIn("クラフト包材", answer)

    @patch("rag_hybrid.ask")
    def test_unscoped_matrix_does_not_replace_booking_guidance(self, ask):
        ask.return_value = dict(query="製品種類を変更したい", source="matrix",
                                products=[], films=[], colors=[], full_catalog=False, history_ids=[])
        self.assertEqual(
            understand_reserve_query(None, "製品種類を変更したい", [], self.matcher),
            ("製品種類を変更したい", None, []),
        )

    @patch("rag_hybrid.ask")
    def test_new_topic_uses_original_even_when_rewrite_contains_old_condition(self, ask):
        ask.return_value = {"query": "ゴールド印刷の場合の賞味期限は？",
                            "source": "knowledge", "history_ids": []}
        self.assertEqual(understand_reserve_query(None, "賞味期限は？", [
            {"role": "user", "content": "ゴールド印刷できますか？"},
        ], self.matcher), ("賞味期限は？", None, []))


    @patch("rag_hybrid.ask")
    def test_selected_followup_resolves_its_original_user_dependencies(self, ask):
        first = {"role": "user", "content": "ゴールド印刷できますか？"}
        second = {"role": "user", "content": "どのような外装にできますか？"}
        remember_reserve_resolution(second, "ゴールド印刷が可能な外装は？",
                                    {"filters": {"colors": ["ゴールド"]}}, [first])
        ask.return_value = dict(query="X型でゴールド印刷が可能な外装", source="matrix",
                                products=["X型"], films=[], colors=["ゴールド"], history_ids=[0])
        _, evidence, relevant = understand_reserve_query(None, "X型の場合は？", [second], self.matcher)
        self.assertEqual(relevant, [first, {"role": "user", "content": second["content"]}])
        self.assertEqual(evidence["filters"]["colors"], ["ゴールド"])
        self.assertEqual(ask.call_args.args[3]["history"][0]["resolved_query"], "ゴールド印刷が可能な外装は？")
