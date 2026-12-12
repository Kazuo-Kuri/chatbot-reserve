from unittest import TestCase
from unittest.mock import patch

from rag_knowledge_e2 import answer_e2, render_matrix
from rag_hybrid import INSUFFICIENT


class MatrixOutputTests(TestCase):
    def test_filters_do_not_appear_as_matches(self):
        for products, films, colors, rows in (
            (["P"], [], [], {"P": {"F": ["C"]}}),
            (["P","Q"], [], [], {"P": {"F": ["C"]}, "Q": {"G": ["D"]}}),
            (["P"], ["F","G"], [], {"P": {"F": ["C"], "G": ["D"]}}),
            (["P"], [], ["C","D"], {"P": {"F": ["C","D"]}}),
            (["P","Q"], ["F","G"], ["C","D"], {"P": {"F": ["C"]}, "Q": {}}),
            (["P"], ["G"], ["D"], {"P": {}}),
            ([], [], [], {"P": {"F": ["C"]}, "Q": {"G": ["D"]}}),
        ):
            with self.subTest(products=products, films=films, colors=colors, rows=rows):
                rendered = render_matrix({"filters": dict(products=products,films=films,colors=colors), "rows":rows})
                condition, result = rendered.split("\n",1)
                self.assertTrue(condition.startswith("検索条件"))
                for matched in rows.values():
                    for film, ink in matched.items():
                        self.assertIn(film+"（"+"・".join(ink)+"）",result)
                if not any(rows.values()):
                    self.assertIn("一致する組み合わせはありません",result)
                if rows=={"P":{"F":["C"]},"Q":{}}:
                    self.assertNotIn("G",result)
                    self.assertNotIn("D",result)


class E2ResponseTests(TestCase):
    docs={"k":{"kind":"knowledge","text":"条件によって手順が異なる。"}}

    def evaluate(self,generated,review):
        events=[]
        with patch("rag_knowledge_e2.retrieve",return_value=self.docs), patch(
            "rag_knowledge_e2.ask",side_effect=[generated,review]
        ) as ask:
            outcome=answer_e2(None,"質問","質問",[],[],self.docs,diagnose=lambda event,data:events.append((event,data)))
        return outcome,events,ask.call_count

    def test_acknowledgement_uses_review_without_business_evidence(self):
        outcome,events,count=self.evaluate(dict(status="acknowledgement",answer="ご連絡ありがとうございます。",
            conflict=False,evidence_ids=[],calculations={}),{"valid":True})
        self.assertEqual(outcome,("ご連絡ありがとうございます。","acknowledgement",{}))
        self.assertEqual(count,2)
        self.assertEqual([name for name,_ in events],
            ["input","retrieval","generation_sources","generated","validation","review","final"])

    def test_rejected_omission_is_diagnosed(self):
        outcome,events,_=self.evaluate(dict(status="answered",answer="先に手続きしてください。",
            conflict=False,evidence_ids=["k"]),{"valid":False,"reason":"適用条件が抜けています"})
        self.assertEqual(outcome[0],INSUFFICIENT)
        self.assertIn(("review",{"valid":False,"reason":"適用条件が抜けています","condition_omission":None}),events)
        self.assertIn(("fallback",{"used":True,"reason":"no_verified_answer"}),events)

    def test_grounded_partial_answer_is_preserved(self):
        response="通常の手順は利用できます。個別の状況を確認するには対象を教えてください。"
        outcome,_,_=self.evaluate(dict(status="answered",answer=response,conflict=False,
            evidence_ids=["k"]),{"valid":True})
        self.assertEqual(outcome[0],response)
