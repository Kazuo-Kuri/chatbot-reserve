"""Experimental E2. Keep the arithmetic and answer safety checks from E."""
from decimal import DecimalException
import re

from rag_knowledge import (
    ANSWER_MODEL, CONTEXT_RULES, INSUFFICIENT, OUTSIDE, REVIEW_MODEL,
    ask, retrieve, verified_answer,
)

ANSWER_PROMPT = '\nJSON {status,answer,evidence_ids,conflict,calculations} を返す。\nstatus は answered（直接回答）、inferred（推論）、ambiguous（条件不足）、insufficient（情報不足・個別対応）、\noutside（対応範囲外）。Knowledgeを引用し、FAQは適用条件が同じ場合の補助だけに使う。\n対象候補を条件別に案内できる場合は聞き返さない。ambiguous は不足条件を尋ねるだけにする。\n関連する矛盾が解消できなければ conflict=true。根拠のない保証や余計な合計値を出さない。\n数値の出典は引用したKnowledgeまたはユーザー発言。単位・式・適用条件が明確な場合のみ計算する。\n申告された期間・数量が資料の許容範囲に収まるかの判定も推論として答えられる。\n数量が漢数字で書かれている場合は必要がなければ元の表記を維持する。\n計算する場合は必ず status="inferred"。answer の例は「必要量は{計算:A}kgです。」。\nこの例では実際の計算結果の数値を answer のどこにも書かない。コードが {計算:A} を置換する。\n式自体の表示には出典にある入力値を使えるが、等号の右辺は必ずプレースホルダーだけにする。\ncalculations に\n{"A":{"unit":"結果の単位","expression":{"op":"multiply","args":[{"source":"資料ID","value":"資料の数値"},\n{"source":"current","value":"質問にある数値"}]}}} の形式で対応する式を示す。\n演算は add, subtract, multiply, divide, ceil。入力の出典には資料IDまたは user_turns のキーを使う。\n計算と関係ない回答では calculations={}。g→kgの換算は g_per_kg の1000で除算する。\n単位は回答本文の計算結果の直後にも示す。'


def normalize_operands(node):
    if not isinstance(node, dict):
        return
    value = node.get("value")
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?", value):
        node["value"] = value.replace(",", "")
    if isinstance(node.get("args"), list):
        for child in node["args"]:
            normalize_operands(child)


def answer_e2(client, question, rewritten, history, groups, documents, depth=15):
    all_knowledge = {key: doc for key, doc in documents.items() if doc["kind"] == "knowledge"}
    users = {"current": question}
    users.update({f"history{i}": turn["content"] for i, turn in enumerate(history)
                  if turn.get("role") == "user" and isinstance(turn.get("content"), str)})
    context = {"user_turns": users, "rewrite": rewritten}
    try:
        candidates = retrieve(client, question, rewritten, groups, documents, independent_depth=depth)
    except Exception:
        candidates = {}
    primary = {key: doc for key, doc in candidates.items() if doc["kind"] == "knowledge"}
    faq = {key: doc for key, doc in candidates.items() if doc["kind"] == "faq"}
    for knowledge in (primary or all_knowledge, all_knowledge):
        evidence = {**knowledge, **faq}
        result = ask(client, ANSWER_MODEL, CONTEXT_RULES + ANSWER_PROMPT + """
提示したKnowledgeから適用条件を判断する。FAQ候補は意図・製品・適用条件が一致する場合のみ補助に使う。
PSI業務の実行依頼には、実行の可否とは別に、資料にある利用者向け手順や窓口を答える。
回答は質問の解決に必要な内容だけに絞る。手順は箇条書きで書く。
質問の数値は原文の単位・表記で保持する。言い換えだけに出る換算値や前提は回答に使わない。
操作を代行できなくても、根拠付きの利用者向け案内がある場合は answered とする。""",
                     {**context, "documents": evidence})
        if isinstance(result.get("answer"), str):
            result["answer"] = re.sub(r"(?m)^([ \t]*)[0-9]+[.)][ \t]+", r"\1- ", result["answer"])
        if isinstance(result.get("calculations"), dict):
            for calculation in result["calculations"].values():
                if isinstance(calculation, dict):
                    normalize_operands(calculation.get("expression"))
        if result.get("status") == "outside" and result.get("conflict") is False:
            scope = ask(client, REVIEW_MODEL, CONTEXT_RULES +
                        '質問には回答せず、PSIの事業との関連性だけを判定する。'
                        '出力はJSON {"outside":true} または {"outside":false} のみ。',
                        context)
            if scope.get("outside") is True:
                return OUTSIDE, "outside", {}
        if result.get("status") in ("outside", "insufficient") and result.get("evidence_ids"):
            # A label can disagree with useful procedural guidance in the body.
            # Any promoted guidance still needs primary evidence and independent review.
            result["status"] = "answered"
        try:
            answer, status, cited = verified_answer(result, evidence, users)
        except (ValueError, DecimalException):
            answer, status, cited = "", "insufficient", {}
        if status in ("answered", "inferred", "ambiguous"):
            review = ask(client, REVIEW_MODEL, CONTEXT_RULES + """
JSON {valid:true} または {valid:false,reason:理由} を返す。
対象や条件の誤り、根拠のない事実・価格・仕様・例外、同一適用条件の矛盾、誤った計算や単位、
未実行業務の主張・約束があれば棄却。資料から導ける推論、妥当な留保、条件を尋ねるだけの回答は許可する。
表現上の違いや、質問に必要のない情報を省いたことだけで棄却しない。""",
                         {**context, "answer": answer, "result": result, "references": cited,
                          "related": {key: doc for key, doc in primary.items() if key not in cited}})
            if review.get("valid") is True:
                return answer, status, cited
        if knowledge == all_knowledge or result.get("conflict") is True:
            break
    return INSUFFICIENT, "insufficient", {}
