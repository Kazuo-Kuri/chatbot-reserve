# app.py
import os
import json
import time
import base64
import ipaddress

from rag_artifacts import load_artifacts
from rag_hybrid import answer_question, choose, retrieve
from rag_knowledge_e2 import answer_e2
import threading
import traceback
from datetime import datetime
from typing import Any, cast

from dotenv import load_dotenv

# proxy 環境変数の削除
for var in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"]:
    os.environ.pop(var, None)

from flask import Flask, request, jsonify
from werkzeug.exceptions import RequestEntityTooLarge
from flask_cors import CORS
from flask_limiter import Limiter
from google.oauth2 import service_account
from googleapiclient.discovery import build
from openai import OpenAI
import faiss
import numpy as np

from product_film_matcher import ProductFilmMatcher
from query_expander import expand_query
from expand_reserve_query import remember_reserve_resolution, understand_reserve_query


# ============================================================
# 1. 共通設定
# ============================================================

EMBED_MODEL = "text-embedding-3-small"

VECTOR_PATH = "data/vector_data.npy"
INDEX_PATH = "data/index.faiss"

RESERVE_VECTOR_PATH = "data/reserve_vector_data.npy"
RESERVE_INDEX_PATH = "data/reserve_index.faiss"

load_dotenv()


# ============================================================
# Flask
# ============================================================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

DEFAULT_ALLOWED_ORIGIN = "https://chatbot-re.psi-coffee.com"

allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGIN).split(",")
    if origin.strip()
]

if not allowed_origins:
    allowed_origins = [DEFAULT_ALLOWED_ORIGIN]

CORS(
    app,
    resources={
        r"/chat": {"origins": allowed_origins},
        r"/feedback": {"origins": allowed_origins},
    },
)


# ============================================================
# Rate Limit
# ============================================================

def get_rate_limit_key():
    # Renderの公開WebサービスではCloudflareがCF-Connecting-IPを上書きする。
    # 呼び出し元が左端を偽装できるX-Forwarded-Forはレート制限に使用しない。
    if os.getenv("RENDER", "").lower() == "true":
        client_ip = request.headers.get("CF-Connecting-IP", "").strip()
        try:
            return str(ipaddress.ip_address(client_ip))
        except ValueError:
            pass

    return request.remote_addr or "unknown"


limiter = Limiter(
    key_func=get_rate_limit_key,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)


# ============================================================
# OpenAI
# ============================================================

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=20.0, max_retries=0)


# ============================================================
# セッション履歴
# ============================================================

session_histories: dict[str, dict[str, Any]] = {}
HISTORY_TTL = 1800


def get_session_history(session_id: str):
    now = time.time()
    session = session_histories.get(session_id)

    if not session or now - session["last_active"] > HISTORY_TTL:
        session_histories[session_id] = {
            "last_active": now,
            "history": [],
        }
    else:
        session_histories[session_id]["last_active"] = now

    return session_histories[session_id]["history"]


def add_to_session_history(session_id: str, role: str, content: str):
    history = get_session_history(session_id)
    turn = {"role": role, "content": content}
    history.append(turn)

    if len(history) > 10:
        history[:] = history[-10:]
    return turn


# ============================================================
# Embedding
# ============================================================

def get_embedding(text: str):
    if not text or not text.strip():
        raise ValueError("空のテキストには埋め込みを生成できません")

    try:
        response = client.embeddings.create(
            model=EMBED_MODEL,
            input=[text],
        )

        if not response.data or not response.data[0].embedding:
            raise ValueError("埋め込みデータが空です")

        return np.array(
            response.data[0].embedding,
            dtype="float32",
        )

    except Exception as e:
        print("❌ Embedding error:", e)
        raise


# ============================================================
# 通常用 FAQ
# ============================================================

from rag_corpus import load_corpora

(faq_questions,
 faq_answers,
 knowledge_contents,
 metadata_note,
 search_corpus,
 source_flags,
 reserve_faq_questions,
 reserve_faq_answers,
 reserve_knowledge_contents,
 reserve_search_corpus,
 reserve_source_flags) = load_corpora()

# ============================================================
# FAISS
#
# faiss のPython型定義がPylanceに完全対応していないため、
# cast(Any, faiss) を通して型チェック上の誤警告を回避する。
# 実行処理自体は従来と同じ。
# ============================================================

faiss_api = cast(Any, faiss)


# ============================================================
# 通常用 FAISS
# ============================================================

vector_data, index = load_artifacts(search_corpus, VECTOR_PATH, INDEX_PATH)
reserve_vector_data, reserve_index = load_artifacts(
    reserve_search_corpus, RESERVE_VECTOR_PATH, RESERVE_INDEX_PATH
)


# ============================================================
# チャットボット種別判定
#
# 質問内容ではなく、アクセス元Originで
# 予約システム用チャットボットかどうかを判定する。
# ============================================================

RESERVE_CHAT_ORIGIN = os.getenv(
    "RESERVE_CHAT_ORIGIN",
    "https://chatbot-re.psi-coffee.com",
).rstrip("/")


def is_reserve_chat_request():
    origin = request.headers.get(
        "Origin",
        "",
    ).rstrip("/")

    return origin == RESERVE_CHAT_ORIGIN


# ============================================================
# インデックス整合性チェック
# ============================================================

def validate_search_index(
    vectors,
    search_index,
    corpus,
    label,
):
    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(corpus)
        or search_index.ntotal != len(corpus)
        or vectors.shape[1] != search_index.d
    ):
        raise ValueError(
            f"{label}: "
            "corpus / vectors / FAISS の"
            "件数または次元が不一致です"
        )


validate_search_index(
    vector_data,
    index,
    search_corpus,
    "通常",
)

validate_search_index(
    reserve_vector_data,
    reserve_index,
    reserve_search_corpus,
    "予約",
)


# ============================================================
# Google Sheets
# ============================================================

SPREADSHEET_ID = os.getenv("SPREADSHEET_ID")

UNANSWERED_SHEET = "faq_suggestions_reserve"
FEEDBACK_SHEET = "feedback_log_reserve"

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets"
]

credentials_base64 = (
    os.getenv("GOOGLE_CREDENTIALS")
    or os.getenv("GOOGLE_CREDENTIALS_BASE64")
)

if not credentials_base64:
    raise ValueError(
        "GOOGLE_CREDENTIALS または "
        "GOOGLE_CREDENTIALS_BASE64 が設定されていません。"
    )

credentials_info = json.loads(
    base64.b64decode(
        credentials_base64
    ).decode("utf-8")
)

credentials = (
    service_account.Credentials
    .from_service_account_info(
        credentials_info,
        scopes=SCOPES,
    )
)

sheet_service = build(
    "sheets",
    "v4",
    credentials=credentials,
).spreadsheets()

sheet_id_cache: dict[str, int] = {}
sheet_write_lock = threading.Lock()


# ============================================================
# Product Film Matcher
# ============================================================

pf_matcher = ProductFilmMatcher(
    "data/product_film_color_matrix.json"
)


# ============================================================
# System Prompt
# ============================================================

with open("system_prompt.txt", encoding="utf-8") as f:
    base_prompt = f.read()


# ============================================================
# 回答モード
# ============================================================

def infer_response_mode(question: str):
    q_len = len(question)

    if q_len < 30:
        return "short"

    if q_len > 100:
        return "long"

    return "default"


# ============================================================
# Chat Log
# ============================================================

CHAT_LOG_SHEET = "chat_logs_reserve"


# ============================================================
# Google Sheets 行追加
# ============================================================

def insert_log_row(
    sheet_name,
    values,
):
    with sheet_write_lock:
        sheet_id = sheet_id_cache.get(
            sheet_name
        )

        if sheet_id is None:
            spreadsheet = (
                sheet_service.get(
                    spreadsheetId=SPREADSHEET_ID,
                    fields=(
                        "sheets.properties"
                        "(sheetId,title)"
                    ),
                ).execute()
            )

            sheet_id = next(
                (
                    sheet["properties"]["sheetId"]
                    for sheet in spreadsheet.get(
                        "sheets",
                        [],
                    )
                    if (
                        sheet.get(
                            "properties",
                            {},
                        ).get("title")
                        == sheet_name
                    )
                ),
                None,
            )

            if sheet_id is None:
                raise ValueError(
                    f"Sheet not found: {sheet_name}"
                )

            sheet_id_cache[
                sheet_name
            ] = sheet_id

        cell_values = []

        for value in values:
            if isinstance(
                value,
                bool,
            ):
                user_entered_value = {
                    "boolValue": value
                }

            elif isinstance(
                value,
                (int, float),
            ):
                user_entered_value = {
                    "numberValue": value
                }

            else:
                user_entered_value = {
                    "stringValue": str(value)
                }

            cell_values.append(
                {
                    "userEnteredValue":
                    user_entered_value
                }
            )

        sheet_service.batchUpdate(
            spreadsheetId=SPREADSHEET_ID,
            body={
                "requests": [
                    {
                        "insertDimension": {
                            "range": {
                                "sheetId": sheet_id,
                                "dimension": "ROWS",
                                "startIndex": 1,
                                "endIndex": 2,
                            },
                            "inheritFromBefore": False,
                        }
                    },
                    {
                        "updateCells": {
                            "start": {
                                "sheetId": sheet_id,
                                "rowIndex": 1,
                                "columnIndex": 0,
                            },
                            "rows": [
                                {
                                    "values": cell_values
                                }
                            ],
                            "fields": "userEnteredValue",
                        }
                    },
                ]
            },
        ).execute()


# ============================================================
# ログ記録
# ============================================================

def log_chat_history(
    user_q,
    answer,
    source_type,
    is_unanswered,
):
    try:
        insert_log_row(
            CHAT_LOG_SHEET,
            [
                datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                user_q.strip(),
                answer.strip(),
                source_type,
                str(
                    is_unanswered
                ).lower(),
            ],
        )

    except Exception as e:
        print(
            "❌ ログ出力失敗:",
            e,
        )


# ============================================================
# Greeting
# ============================================================

GREETING_PATTERNS = [
    "こんにちは",
    "こんばんは",
    "おはよう",
    "はじめまして",
    "宜しくお願いします",
    "よろしくお願いします",
]


# ============================================================
# JSON Request
# ============================================================

def parse_json_request():
    if not request.is_json:
        return (
            None,
            (
                jsonify(
                    {
                        "error":
                        "JSON形式で送信してください。"
                    }
                ),
                415,
            ),
        )

    data = request.get_json(
        silent=True
    )

    if not isinstance(
        data,
        dict,
    ):
        return (
            None,
            (
                jsonify(
                    {
                        "error":
                        "正しいJSON形式で送信してください。"
                    }
                ),
                400,
            ),
        )

    return data, None


# ============================================================
# Session ID
# ============================================================

def is_valid_session_id(
    session_id,
):
    return (
        isinstance(
            session_id,
            str,
        )
        and bool(
            session_id.strip()
        )
        and len(
            session_id
        ) <= 128
        and all(
            char.isprintable()
            for char in session_id
        )
    )


# ============================================================
# Error Handler
# ============================================================

@app.errorhandler(413)
def request_too_large(
    _error,
):
    return jsonify(
        {
            "error":
            (
                "送信データが大きすぎます。"
                "内容を短くして"
                "再度お試しください。"
            )
        }
    ), 413


@app.errorhandler(429)
def rate_limit_exceeded(
    _error,
):
    return jsonify(
        {
            "error":
            (
                "リクエストが多すぎます。"
                "時間をおいて"
                "再度お試しください。"
            )
        }
    ), 429


# ============================================================
# Chat API
# ============================================================

def make_documents(prefix, questions, answers, knowledge):
    documents = {
        f"{prefix}{i}": {"kind": "faq", "text": f"Q: {question}\nA: {answer}"}
        for i, (question, answer) in enumerate(zip(questions, answers))
    }
    documents.update({
        f"{prefix}{i}": {"kind": "knowledge", "text": content}
        for i, content in enumerate(knowledge, len(questions))
    })
    return documents


@app.route(
    "/chat",
    methods=["POST"],
)
@limiter.limit(
    "10 per minute; 100 per hour"
)
def chat():
    try:
        data, error_response = (
            parse_json_request()
        )

        if error_response is not None:
            return error_response

        if data is None:
            return jsonify(
                {
                    "error":
                    "正しいJSON形式で送信してください。"
                }
            ), 400

        question = data.get(
            "question",
            "",
        )

        session_id = data.get(
            "session_id",
            "",
        )

        if not isinstance(
            question,
            str,
        ):
            return jsonify(
                {
                    "error":
                    "質問は文字列で入力してください。"
                }
            ), 400

        user_q = question.strip()

        if not user_q:
            return jsonify(
                {
                    "error":
                    "質問がありません"
                }
            ), 400

        if len(user_q) > 2000:
            return jsonify(
                {
                    "error":
                    "質問は2000文字以内で入力してください。"
                }
            ), 400

        if not is_valid_session_id(
            session_id
        ):
            return jsonify(
                {
                    "error":
                    "有効なセッションIDを指定してください。"
                }
            ), 400

        session_id = cast(
            str,
            session_id,
        )

        # ----------------------------------------------------
        # Greeting
        # ----------------------------------------------------

        if any(
            greet in user_q
            for greet in GREETING_PATTERNS
        ):
            reply = (
                "こんにちは！"
                "ご質問があれば"
                "お気軽にどうぞ。"
            )

            add_to_session_history(
                session_id,
                "assistant",
                reply,
            )

            return jsonify(
                {
                    "response": reply,
                    "original_question": user_q,
                    "expanded_question": user_q,
                }
            )

        # ----------------------------------------------------
        # Session History
        # ----------------------------------------------------

        session_history = list(
            get_session_history(
                session_id
            )
        )

        user_turn = add_to_session_history(
            session_id,
            "user",
            user_q,
        )

        # ----------------------------------------------------
        # Chatbot Type
        #
        # 質問文ではなく、アクセス元Originで判定
        # ----------------------------------------------------

        use_reserve = (
            is_reserve_chat_request()
        )

        # ----------------------------------------------------
        # Query Expansion
        # ----------------------------------------------------

        matrix_evidence = None
        if use_reserve:
            expanded_q, matrix_evidence, relevant_history = understand_reserve_query(
                client, user_q, session_history, pf_matcher
            )
            remember_reserve_resolution(user_turn, expanded_q, matrix_evidence, relevant_history)
        else:
            expanded_q = expand_query(user_q, session_history)
            film_match = pf_matcher.match(user_q, session_history)
            if film_match.get("type") == "matrix_combinations" and any(
                word in user_q for word in ("フィルム", "包材", "外装", "素材", "印刷色", "カラー")
            ):
                answer = pf_matcher.format_match_info(film_match, fallback=not film_match.get("matched"))
                add_to_session_history(session_id, "assistant", answer)
                log_chat_history(user_q, answer, "product_film_matrix", False)
                return jsonify({"response": answer, "original_question": user_q, "expanded_question": expanded_q})

        groups = [("n", index)]
        documents = make_documents("n", faq_questions, faq_answers, knowledge_contents)
        if use_reserve:
            groups.append(("r", reserve_index))
            documents.update(make_documents(
                "r", reserve_faq_questions, reserve_faq_answers, reserve_knowledge_contents
            ))

        if use_reserve:
            answer, status, evidence = answer_e2(
                client, user_q, expanded_q, relevant_history, groups, documents, matrix=matrix_evidence
            )
        else:
            try:
                candidates = retrieve(client, user_q, expanded_q, groups, documents)
            except Exception:
                # Full FAQ fallback still works when only the embedding endpoint fails.
                candidates = {}
                print("[ERROR retrieving RAG evidence]")
            selected, sufficient = choose(client, user_q, expanded_q, candidates) if candidates else ({}, False)
            answer, status, evidence = answer_question(
                client, base_prompt, user_q, selected, sufficient, documents, candidates
            )
        used_sources = {
            ("reserve_" if key.startswith("r") else "") + doc["kind"]
            for key, doc in evidence.items()
        }

        # ----------------------------------------------------
        # 未回答ログ
        # ----------------------------------------------------

        if status == "insufficient":
            try:
                insert_log_row(
                    UNANSWERED_SHEET,
                    [
                        datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        user_q,
                        "未回答",
                        1,
                    ],
                )

            except Exception:
                print(
                    "[ERROR writing unanswered log]"
                )
                traceback.print_exc()

        # ----------------------------------------------------
        # Session History
        # ----------------------------------------------------

        add_to_session_history(
            session_id,
            "assistant",
            answer,
        )

        # ----------------------------------------------------
        # 回答ソース
        # ----------------------------------------------------

        if used_sources:
            source_type = "+".join(
                sorted(
                    used_sources
                )
            )
        else:
            source_type = (
                "reserve"
                if use_reserve
                else "normal"
            )

        is_unanswered = status == "insufficient"

        log_chat_history(
            user_q,
            answer,
            source_type,
            is_unanswered,
        )

        return jsonify(
            {
                "response":
                answer,
                "original_question":
                user_q,
                "expanded_question":
                expanded_q,
            }
        )

    except RequestEntityTooLarge:
        raise

    except Exception:
        print(
            "[ERROR in /chat]"
        )

        traceback.print_exc()

        return jsonify(
            {
                "response":
                (
                    "一時的なエラーが発生しました。"
                    "時間をおいて"
                    "再度お試しください。"
                )
            }
        ), 500


# ============================================================
# Feedback API
# ============================================================

@app.route(
    "/feedback",
    methods=["POST"],
)
@limiter.limit(
    "20 per minute; 200 per hour"
)
def feedback():
    data, error_response = (
        parse_json_request()
    )

    if error_response is not None:
        return error_response

    if data is None:
        return jsonify(
            {
                "error":
                "正しいJSON形式で送信してください。"
            }
        ), 400

    question = data.get(
        "question",
        "",
    )

    answer = data.get(
        "answer",
        "",
    )

    feedback_value = data.get(
        "feedback",
        "",
    )

    reason = data.get(
        "reason",
        "",
    )

    if not isinstance(
        question,
        str,
    ):
        return jsonify(
            {
                "error":
                "フィードバック項目は文字列で送信してください。"
            }
        ), 400

    if not isinstance(
        answer,
        str,
    ):
        return jsonify(
            {
                "error":
                "フィードバック項目は文字列で送信してください。"
            }
        ), 400

    if not isinstance(
        feedback_value,
        str,
    ):
        return jsonify(
            {
                "error":
                "フィードバック項目は文字列で送信してください。"
            }
        ), 400

    if not isinstance(
        reason,
        str,
    ):
        return jsonify(
            {
                "error":
                "フィードバック項目は文字列で送信してください。"
            }
        ), 400

    question = question.strip()
    answer = answer.strip()
    feedback_value = feedback_value.strip()
    reason = reason.strip()

    if not all(
        [
            question,
            answer,
            feedback_value,
        ]
    ):
        return jsonify(
            {
                "error":
                "不完全なフィードバックデータです"
            }
        ), 400

    if (
        len(question) > 2000
        or len(answer) > 10000
        or len(feedback_value) > 100
        or len(reason) > 2000
    ):
        return jsonify(
            {
                "error":
                (
                    "フィードバックの入力文字数が"
                    "上限を超えています。"
                )
            }
        ), 400

    try:
        insert_log_row(
            FEEDBACK_SHEET,
            [
                datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                question,
                answer,
                feedback_value,
                reason,
            ],
        )

    except Exception:
        print(
            "[ERROR writing feedback]"
        )
        traceback.print_exc()

        return jsonify(
            {
                "error":
                (
                    "フィードバックを"
                    "保存できませんでした。"
                    "時間をおいて"
                    "再度お試しください。"
                )
            }
        ), 503

    return jsonify(
        {
            "status":
            "success"
        }
    )


# ============================================================
# Health Check
# ============================================================

@app.route(
    "/",
    methods=["GET"],
)
def home():
    return "Chatbot API is running."


# ============================================================
# Local Run
# ============================================================

if __name__ == "__main__":
    app.run(debug=True)
