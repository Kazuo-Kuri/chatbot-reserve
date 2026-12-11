"""Shared corpus ordering for generation and serving."""
import json
import os
from typing import Any


def load_corpora():
    with open("data/faq.json", encoding="utf-8") as f:
        faq_items = json.load(f)

    faq_questions = [
        item["question"]
        for item in faq_items
    ]

    faq_answers = [
        item["answer"]
        for item in faq_items
    ]


    # ============================================================
    # 通常用 Knowledge
    # ============================================================

    with open("data/knowledge.json", encoding="utf-8") as f:
        knowledge_dict = json.load(f)

    knowledge_contents = [
        f"{category}：{text}"
        for category, texts in knowledge_dict.items()
        for text in texts
    ]


    # ============================================================
    # 通常用 Metadata
    # ============================================================

    metadata_note = ""
    metadata: dict[str, Any] = {}
    metadata_path = "data/metadata.json"

    if os.path.exists(metadata_path):
        with open(metadata_path, encoding="utf-8") as f:
            loaded_metadata = json.load(f)

        if isinstance(loaded_metadata, dict):
            metadata = loaded_metadata

        metadata_note = (
            f"{metadata.get('title', '')} "
            f"(種類: {metadata.get('type', '')}, "
            f"優先度: {metadata.get('priority', '')})"
        )


    # 通常用生成スクリプトは末尾にメタ情報を1件追加する。
    index_metadata_note = ""

    if metadata_note:
        index_metadata_note = (
            f"【ファイル情報】"
            f"{metadata.get('title', '')}"
            f"（種類：{metadata.get('type', '')}、"
            f"優先度：{metadata.get('priority', '')}）"
        )

    search_corpus = (
        [f"{q} {a}" for q, a in zip(faq_questions, faq_answers)]
        + knowledge_contents
        + [index_metadata_note]
    )

    source_flags = (
        ["faq"] * len(faq_questions)
        + ["knowledge"] * len(knowledge_contents)
        + ["metadata"]
    )


    # ============================================================
    # 予約システム用 FAQ
    # ============================================================

    with open("data/reserve_faq.json", encoding="utf-8") as f:
        reserve_faq_items = json.load(f)

    reserve_faq_items = [
        item
        for item in reserve_faq_items
        if item.get("question") and item.get("answer")
    ]

    reserve_faq_questions = [
        item["question"]
        for item in reserve_faq_items
    ]

    reserve_faq_answers = [
        item["answer"]
        for item in reserve_faq_items
    ]


    # ============================================================
    # 予約システム用 Knowledge
    # ============================================================

    with open("data/reserve_knowledge.json", encoding="utf-8") as f:
        reserve_knowledge_dict = json.load(f)

    reserve_knowledge_contents = [
        f"{category}：{text}"
        for category, texts in reserve_knowledge_dict.items()
        for text in texts
    ]


    # ============================================================
    # 予約システム用 検索対象とフラグ
    # ============================================================

    reserve_search_corpus = [
        f"{q} {a}"
        for q, a in zip(
            reserve_faq_questions,
            reserve_faq_answers,
        )
    ] + reserve_knowledge_contents

    reserve_source_flags = (
        ["faq"] * len(reserve_faq_questions)
        + ["knowledge"] * len(reserve_knowledge_contents)
    )


    # ============================================================
    # 予約システム用 Metadata
    # ============================================================

    reserve_metadata_path = "data/reserve_metadata.json"

    if os.path.exists(reserve_metadata_path):
        with open(reserve_metadata_path, encoding="utf-8") as f:
            loaded_reserve_metadata = json.load(f)

        reserve_metadata: dict[str, Any] = {}

        if isinstance(loaded_reserve_metadata, dict):
            reserve_metadata = loaded_reserve_metadata

        reserve_search_corpus.append(
            f"【ファイル情報】"
            f"{reserve_metadata.get('title', '')}"
            f"（種類：{reserve_metadata.get('type', '')}、"
            f"優先度：{reserve_metadata.get('priority', '')}）"
        )

        reserve_source_flags.append("metadata")

    return (
        faq_questions,
        faq_answers,
        knowledge_contents,
        metadata_note,
        search_corpus,
        source_flags,
        reserve_faq_questions,
        reserve_faq_answers,
        reserve_knowledge_contents,
        reserve_search_corpus,
        reserve_source_flags,
    )
