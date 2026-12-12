"""Experimental E2. Keep the arithmetic and answer safety checks from E."""
from decimal import DecimalException
import re
import json

from expand_reserve_query import RESERVATION_INTENT_RULES
from rag_knowledge import (
    ANSWER_MODEL, CONTEXT_RULES, INSUFFICIENT, OUTSIDE, REVIEW_MODEL, numbers,
    ask, retrieve, verified_answer,
)

ANSWER_PROMPT = '\nJSON {status,answer,evidence_ids,conflict,calculations} を返す。\nstatus は answered（直接回答）、inferred（推論）、ambiguous（条件不足）、insufficient（情報不足・個別対応）、\noutside（対応範囲外）。Knowledgeを引用し、FAQは適用条件が同じ場合の補助だけに使う。\n対象候補を条件別に案内できる場合は聞き返さない。ambiguous は不足条件を尋ねるだけにする。\n関連する矛盾が解消できなければ conflict=true。根拠のない保証や余計な合計値を出さない。\n数値の出典は引用したKnowledgeまたはユーザー発言。単位・式・適用条件が明確な場合のみ計算する。\n申告された期間・数量が資料の許容範囲に収まるかの判定も推論として答えられる。\n計算する場合は必ず status="inferred"。answer の例は「必要量は{計算:A}kgです。」。\nこの例では実際の計算結果の数値を answer のどこにも書かない。コードが {計算:A} を置換する。\n式自体の表示には出典にある入力値を使えるが、等号の右辺は必ずプレースホルダーだけにする。\ncalculations に\n{"A":{"unit":"結果の単位","expression":{"op":"multiply","args":[{"source":"資料ID","value":"資料の数値"},\n{"source":"current","value":"質問にある数値"}]}}} の形式で対応する式を示す。\n演算は add, subtract, multiply, divide, ceil。入力の出典には資料IDまたは user_turns のキーを使う。\n計算と関係ない回答では calculations={}。g→kgの換算は g_per_kg の1000で除算する。\n単位は回答本文の計算結果の直後にも示す。'


def normalize_operands(node):
    if not isinstance(node, dict):
        return
    value = node.get("value")
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?", value):
        node["value"] = value.replace(",", "")
    if isinstance(node.get("args"), list):
        for child in node["args"]:
            normalize_operands(child)


def render_matrix(matrix):
    """Use only registered values when prose could not be verified."""
    filters, rows = matrix["filters"], matrix["rows"]
    for key in ("products", "films", "colors"):
        if not isinstance(filters.get(key), list):
            return None
    titles = {"products": "製品", "films": "外装", "colors": "印刷色"}
    scope = "、".join(f"{titles[k]}「{'・'.join(filters[k])}」" for k in titles if filters[k])
    scope = scope or "全製品"
    grouped = {}
    empty = []
    for product, films in rows.items():
        if not films:
            empty.append(product)
            continue
        groups = {}
        for film, colors in films.items():
            groups.setdefault(tuple(colors), []).append(film)
        key = tuple((tuple(names), colors) for colors, names in groups.items())
        grouped.setdefault(key, []).append(product)
    if not grouped:
        return f"検索条件：{scope}\n登録表に一致する組み合わせはありません。"
    lines = [f"検索条件：{scope}", "登録表に一致した外装・単色印刷の組み合わせです。"]
    for groups, products in grouped.items():
        lines.append("・" + "／".join(products))
        for films, colors in groups:
            detail = "、".join(films)
            if colors:
                detail += "（" + "・".join(colors) + "）"
            lines.append("  - " + detail)
    if empty:
        lines.append("該当する登録がない製品：" + "、".join(empty))
    return "\n".join(lines)


def remove_inline_reference_labels(answer, refs):
    """Remove display-only labels when the same ID is in structured citations."""
    if not isinstance(refs, list):
        return answer
    for ref in refs:
        if isinstance(ref, str) and re.fullmatch(r"[nr][0-9]+", ref):
            answer = answer.replace(f"【{ref}】", "").replace(f"[{ref}]", "").replace(f"［{ref}］", "")
    return answer


def answer_e2(client, question, rewritten, history, groups, documents, depth=15, *, matrix=None, diagnose=None):
    def record(event, **fields):
        if diagnose is not None:
            diagnose(event, fields)

    def finish(answer, status, cited):
        record("final", answer=answer, status=status, refs=list(cited))
        return answer, status, cited

    record("input", question=question, rewrite=rewritten,
           history=[turn["content"] for turn in history if turn.get("role") == "user"],
           route=matrix["scope"] if matrix else "knowledge")
    all_knowledge = {key: doc for key, doc in documents.items() if doc["kind"] == "knowledge"}
    users = {"current": question}
    users.update({f"history{i}": turn["content"] for i, turn in enumerate(history)
                  if turn.get("role") == "user" and isinstance(turn.get("content"), str)})
    context = {"user_turns": users, "rewrite": rewritten}
    matrix_docs = {}
    if matrix:
        matrix_docs["matrix"] = {"kind": "knowledge", "text": json.dumps(matrix, ensure_ascii=False)}
    try:
        candidates = {} if matrix and matrix["scope"] == "matrix" else retrieve(client, question, rewritten, groups, documents, independent_depth=depth)
    except Exception as exc:
        record("retrieval_error", error=type(exc).__name__)
        candidates = {}
    record("retrieval", ranked_ids=list(candidates))
    primary = {key: doc for key, doc in candidates.items() if doc["kind"] == "knowledge"}
    faq = {key: doc for key, doc in candidates.items() if doc["kind"] == "faq"}
    corpora = ({},) if matrix and matrix["scope"] == "matrix" else (primary or all_knowledge, all_knowledge)
    repair = None
    for knowledge in corpora:
        evidence = {**knowledge, **faq, **matrix_docs}
        record("generation_sources", ids=list(evidence))
        result = ask(client, ANSWER_MODEL, CONTEXT_RULES + RESERVATION_INTENT_RULES + ANSWER_PROMPT + """
印刷組合せを尋ねられ matrix がある場合は、対応可否を matrix だけから判断し引用する。
単純な可否は結論を一文で答え、全一覧を付けない。一覧では同じ包材をまとめ、製品差だけ補足する。
該当行がない指定条件は、その製品・包材・単色印刷色の組合せだけが登録表上非対応。
JAN・QRそれぞれの可否、表面と裏面一括表示の違い、読み取り制限はKnowledgeから別々に評価し引用する。
混合質問で片方しか確定できない場合は確認できた側を答え、確認できない範囲を明記する。色の登録からコードの可否を推論しない。
十分な資料で回答できる部分を先に答え、未確定部分だけ具体的な確認質問や個別窓口へ。既知部分を含む回答は answered とし資料を引用する。
資料IDは evidence_ids のみに記載する。数値は該当する主張・単位・条件まで根拠資料に一致させ、必要なKnowledgeを引用する。FAQだけにある数値は出力しない。
repair がある場合、不合格理由を起点に、質問に役立つ最小限の根拠付き回答へ組み直す。問題のある主張を修正するか、適用条件ごと省く。共通の案内だけ残せるなら、その範囲を明示し、必要な条件だけ確認する。
条件・例外・範囲の一部だけを削除しない。残る情報で回答できない場合は具体的に聞き返すか個別窓口を案内する。
判断や操作が条件で変わる場合、各条件と結論を対で記述する。条件が確定していれば当てはまる枝だけ、未確定なら必要な枝を示すか具体的に聞き返す。
挨拶・謝意・解決報告だけには status=acknowledgement、evidence_ids=[]、calculations={}、conflict=false で短く応じる。
acknowledgement に業務上の事実、外部への案内、受付・実行の主張や約束を含めない。質問があれば通常どおり処理する。
提示したKnowledgeから適用条件を判断する。FAQ候補は意図・製品・適用条件が一致する場合のみ補助に使う。
PSI業務の実行依頼には、実行の可否とは別に、資料にある利用者向け手順や窓口を答える。
回答は質問の解決に必要な内容だけに絞る。手順は箇条書きで書く。
質問の数値は原文の単位・表記で保持する。言い換えだけに出る換算値や前提は回答に使わない。
操作を代行できなくても、根拠付きの利用者向け案内がある場合は answered とする。""",
                     {**context, "documents": evidence, **({"repair": repair} if repair else {})})
        record("generated", answer=result.get("answer"), status=result.get("status"),
               refs=result.get("evidence_ids"))
        if isinstance(result.get("answer"), str):
            result["answer"] = re.sub(r"(?m)^([ \t]*)[0-9]+[.)][ \t]+", r"\1- ", result["answer"])
            result["answer"] = remove_inline_reference_labels(result["answer"], result.get("evidence_ids"))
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
                return finish(OUTSIDE, "outside", {})
        if result.get("status") in ("outside", "insufficient") and result.get("evidence_ids"):
            # A label can disagree with useful procedural guidance in the body.
            # Any promoted guidance still needs primary evidence and independent review.
            result["status"] = "answered"
        try:
            if result.get("status") == "acknowledgement" and (
                result.get("evidence_ids") != [] or result.get("calculations") != {}
            ):
                raise ValueError("Acknowledgement must not assert business information")
            answer, status, cited = verified_answer(result, evidence, users)
            if matrix and matrix["scope"] == "matrix" and status in ("answered", "inferred") and "matrix" not in cited:
                raise ValueError("Missing matrix source")
        except (ValueError, DecimalException) as exc:
            repair = {"reason": str(exc), "answer": result.get("answer"), "refs": result.get("evidence_ids")}
            if str(exc) == "Unsupported numerical claim":
                refs = result["evidence_ids"]
                allowed = set().union(*(numbers(evidence[key]["text"]) for key in refs
                                        if evidence[key]["kind"] == "knowledge"),
                                      *(numbers(text) for text in users.values()))
                repair["unsupported_values"] = sorted(str(n) for n in numbers(result["answer"]) - allowed)
            record("validation", valid=False, reason=str(exc),
                   unsupported_values=repair.get("unsupported_values", []))
            answer, status, cited = "", "insufficient", {}
        if status in ("answered", "inferred", "ambiguous", "acknowledgement"):
            record("validation", valid=True)
            review = ask(client, REVIEW_MODEL, CONTEXT_RULES + RESERVATION_INTENT_RULES + """
JSON {valid,reason,condition_omission} を返す。
まず原文と履歴からお客様が明示した条件を確認する。引用資料の条件別の結論と回答の操作順を比較する。
適用条件を省いて手順が一般化されていれば、condition_omission=true とし漏れた条件と結論を reason に示す。
数値の一致だけで許可しない。製品・単位・範囲・数量の意味・適用条件を、数値と一緒に引用資料と照合する。
対象や条件の誤り、根拠のない事実・価格・仕様・例外、同一適用条件の矛盾、誤った計算や単位、
未実行業務の主張・約束があれば棄却。資料から導ける推論、妥当な留保、条件を尋ねるだけの回答は許可する。
matrix があれば、記述した製品・包材・単色印刷色の組合せを登録行と照合する。
複合質問は、色とコード、JANとQR、表面と裏面の条件を独立に検証し、コードについてKnowledgeの引用があるか確認する。
共通項のまとめを全製品共通と誤読させる表現や、色の登録から材質・コード印刷を推測する回答を棄却。
操作手順・結論を変える適用条件が欠け、無条件に読める場合は棄却。明示済みの条件に合わない枝は不要。手続きで困っている質問では、直接操作できない旨だけで終わっていないか確認する。資料にある次の操作を案内するか、その選択に必要な条件を具体的に確認する。誤った手順の一般化と、正しいが次の操作を案内していない説明不足は reason で区別する。
acknowledgement は挨拶・謝意・解決報告だけへの返信で、業務上の主張や約束がない場合だけ許可。
一部資料不足でも、根拠のある部分を説明し、未確定部分を分離した回答は許可する。
表現上の違いや、質問に必要のない情報を省いたことだけで棄却しない。""",
                         {**context, "answer": answer, "result": result, "references": cited,
                          "related": {key: doc for key, doc in primary.items() if key not in cited}})
            accepted = review.get("valid") is True and review.get("condition_omission") is not True
            reason = review.get("reason") or (
                "Missing applicable condition" if review.get("condition_omission") is True else "Answer not accepted"
            )
            record("review", valid=accepted, reason=review.get("reason"),
                   condition_omission=review.get("condition_omission"))
            if accepted:
                return finish(answer, status, cited)
            repair = {"reason": reason, "answer": answer, "refs": list(cited)}
        if knowledge == all_knowledge or result.get("conflict") is True:
            break
    if matrix and matrix["scope"] == "matrix":
        fallback = render_matrix(matrix)
        if fallback:
            record("fallback", used=True, reason="matrix_prose_not_accepted")
            return finish(fallback, "answered", matrix_docs)
    record("fallback", used=True, reason="no_verified_answer")
    return finish(INSUFFICIENT, "insufficient", {})
