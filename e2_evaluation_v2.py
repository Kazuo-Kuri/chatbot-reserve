"""Offline evaluation helpers. Keep v1 results separate from v2."""
import re

RUBRIC_VERSION = "e2-v2"
RESPONSE_TYPES = frozenset({
    "business_answer", "clarification", "partial_answer", "individual_referral",
    "acknowledgement", "outside_scope", "unnecessary_referral",
})


def evaluate_record(answer, grade, response_types, referral_needed, claims, registered_rows):
    """Record reviewer judgments and check structured positive matrix claims."""
    if grade not in tuple("ABCDEFGH") or not set(response_types) <= RESPONSE_TYPES:
        raise ValueError("Invalid assessment")
    if type(referral_needed) is not bool and referral_needed is not None:
        raise ValueError("Invalid referral assessment")
    shown = bool(re.search(r"お問い合わせ(?:フォーム|ページ)|https://psi-coffee\.com/mail\.html", answer))
    allowed = {(product, film, ink) for product, films in registered_rows.items()
               for film, inks in films.items() for ink in inks}
    contradicted = [claim for claim in claims if tuple(claim) not in allowed]
    return {"version": RUBRIC_VERSION, "grade": grade, "response_types": sorted(set(response_types)),
            "form_shown": shown, "referral_needed": referral_needed,
            "unnecessary_referral": shown and referral_needed is False,
            "contradicted_matrix_claims": contradicted}


def make_diagnostic_sink(question_id, stream, redact):
    """Opt-in JSONL for evaluation only. The caller provides redaction."""
    import json

    def sanitize(value):
        if isinstance(value, str):
            return redact(value)
        if isinstance(value, list):
            return [sanitize(item) for item in value]
        return value

    def record(event, fields):
        safe = {key: sanitize(value) for key, value in fields.items()}
        stream.write(json.dumps({"question_id": question_id, "stage": event, **safe}, ensure_ascii=False)+"\n")
        stream.flush()

    return record
