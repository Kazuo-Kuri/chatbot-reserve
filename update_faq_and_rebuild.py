import os
import json
from typing import Any, cast

import numpy as np
import faiss
from google.oauth2 import service_account
from googleapiclient.discovery import build
import openai


# ============================================================
# ローカル実行時のみ .env を読み込む
# ============================================================

if os.getenv("GITHUB_ACTIONS") != "true":
    from dotenv import load_dotenv
    load_dotenv()


# ============================================================
# OpenAI APIキー設定
# ============================================================

openai.api_key = os.getenv("OPENAI_API_KEY")

if not openai.api_key:
    raise ValueError(
        "OPENAI_API_KEY is not set or empty."
    )


# ============================================================
# Google credentials
# ============================================================

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets.readonly"
]

with open(
    "credentials.json",
    "r",
    encoding="utf-8",
) as f:
    credentials_info = json.load(f)


credentials = (
    service_account.Credentials
    .from_service_account_info(
        credentials_info,
        scopes=SCOPES,
    )
)


# ============================================================
# スプレッドシート設定
#
# 通常用FAQなので FAQ シートを読み込む
# ============================================================

SPREADSHEET_ID = (
    os.getenv("SPREADSHEET_ID")
    or "1ApH-A58jUCZSKwTBAyuPZlZTNsv_2RwKGSqZNyaHHfk"
)

RANGE_NAME = (
    os.getenv("FAQ_RANGE")
    or "FAQ!A1:C"
)


sheet_service = build(
    "sheets",
    "v4",
    credentials=credentials,
).spreadsheets()


result = (
    sheet_service
    .values()
    .get(
        spreadsheetId=SPREADSHEET_ID,
        range=RANGE_NAME,
    )
    .execute()
)


values = result.get(
    "values",
    [],
)


# ============================================================
# faq.json を生成
# ============================================================

faq_list = []


for row in values[1:]:
    # 1行目はヘッダー

    if (
        len(row) >= 2
        and row[0].strip()
        and row[1].strip()
    ):

        entry = {
            "question": row[0].strip(),
            "answer": row[1].strip(),
        }

        if (
            len(row) >= 3
            and row[2].strip()
        ):
            entry["category"] = (
                row[2].strip()
            )

        faq_list.append(
            entry
        )


if not faq_list:
    raise ValueError("FAQ source contains no usable rows; preserving existing data.")

os.makedirs(
    "data",
    exist_ok=True,
)


with open(
    "data/faq.json",
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        faq_list,
        f,
        ensure_ascii=False,
        indent=2,
    )


print(
    f"✅ data/faq.json を保存しました。"
    f" FAQ件数: {len(faq_list)}"
)


# ============================================================
# knowledge.json を読み込み
# ============================================================

with open(
    "data/knowledge.json",
    "r",
    encoding="utf-8",
) as f:

    knowledge_dict = json.load(f)


knowledge_contents = [
    f"{category}：{text}"
    for category, texts
    in knowledge_dict.items()
    for text in texts
]


# ============================================================
# metadata（任意）
# ============================================================

metadata_note = ""

metadata_path = (
    "data/metadata.json"
)


if os.path.exists(
    metadata_path
):

    with open(
        metadata_path,
        "r",
        encoding="utf-8",
    ) as f:

        metadata = json.load(f)


    if isinstance(
        metadata,
        dict,
    ):

        metadata_note = (
            f"【ファイル情報】"
            f"{metadata.get('title', '')}"
            f"（種類："
            f"{metadata.get('type', '')}、"
            f"優先度："
            f"{metadata.get('priority', '')}"
            f"）"
        )


# Publish matching vectors and manifest using the shared builder.
from rag_artifacts import main as rebuild_artifacts

rebuild_artifacts()
