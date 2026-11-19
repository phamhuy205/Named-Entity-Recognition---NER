# -*- coding: utf-8 -*-
"""Convert the annotated legal XML corpus to the project's JSON NER format."""

from __future__ import annotations

import argparse
import html
import json
import random
import re
from pathlib import Path

from ner_common import LABEL2ID


TAG_RE = re.compile(r"<(/?)([A-Za-z_][A-Za-z0-9_]*)\b[^>]*>")
ENTITY_TAGS = {"L", "BL", "PL", "HP", "NQ", "TT", "TTLT"}


def _flush_sentence(tokens: list[str], tags: list[str], sentences: list[dict]) -> None:
    if not tokens:
        return
    sentences.append({"tokens": tokens.copy(), "ner_tags": tags.copy()})
    tokens.clear()
    tags.clear()


def _convert_file(path: Path, max_tokens: int = 128) -> list[dict]:
    text = html.unescape(path.read_text(encoding="utf-8"))
    tokens: list[str] = []
    tags: list[str] = []
    sentences: list[dict] = []
    active_entity = False
    previous_tag = "O"

    def append(token: str) -> None:
        nonlocal previous_tag
        if not token:
            return
        tag = "B-ORG" if active_entity and previous_tag not in {"B-ORG", "I-ORG"} else (
            "I-ORG" if active_entity else "O"
        )
        tokens.append(token)
        tags.append(tag)
        previous_tag = tag
        if len(tokens) >= max_tokens or token in {".", "!", "?"}:
            _flush_sentence(tokens, tags, sentences)
            previous_tag = "O"

    position = 0
    for match in TAG_RE.finditer(text):
        if match.start() > position:
            chunk = text[position:match.start()]
            lines = re.split(r"(\n)", chunk)
            for line in lines:
                if line == "\n":
                    _flush_sentence(tokens, tags, sentences)
                    previous_tag = "O"
                else:
                    for token in line.split():
                        append(token)

        is_closing = bool(match.group(1))
        tag = match.group(2)
        if tag in ENTITY_TAGS:
            active_entity = is_closing is False
        position = match.end()

    if position < len(text):
        for token in text[position:].split():
            append(token)
    _flush_sentence(tokens, tags, sentences)

    return [
        {
            "tokens": sentence["tokens"],
            "ner_tags": [LABEL2ID[tag] for tag in sentence["ner_tags"]],
        }
        for sentence in sentences
        if sentence["tokens"]
    ]


def _has_entity(sentence: dict) -> bool:
    return any(tag != LABEL2ID["O"] for tag in sentence["ner_tags"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="data/dataset")
    parser.add_argument("--output-dir", default="data/legal_xml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--max-records",
        type=int,
        default=50000,
        help="Giới hạn tổng số câu XML được tạo; 0 nghĩa là giữ toàn bộ.",
    )
    parser.add_argument(
        "--train-o-ratio",
        type=float,
        default=2.0,
        help="Số câu O-only tối đa cho mỗi câu có thực thể trong tập train.",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    input_dir = (base_dir / args.input_dir).resolve()
    output_dir = (base_dir / args.output_dir).resolve()
    xml_files = sorted(input_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"Không tìm thấy XML tại {input_dir}")

    sentences = []
    seen_sentences = set()
    for xml_file in xml_files:
        file_sentences = []
        for sentence in _convert_file(xml_file):
            signature = tuple(sentence["tokens"])
            if signature in seen_sentences:
                continue
            seen_sentences.add(signature)
            file_sentences.append(sentence)

        sentences.extend(file_sentences)
    if args.max_records > 0 and len(sentences) > args.max_records:
        sentences = random.Random(args.seed).sample(sentences, args.max_records)

    # Split by source file so near-identical passages from one legal document
    # cannot appear in both train and test.
    grouped_sentences = {}
    seen_sentences.clear()
    for xml_file in xml_files:
        file_sentences = []
        for sentence in _convert_file(xml_file):
            signature = tuple(sentence["tokens"])
            if signature in seen_sentences:
                continue
            seen_sentences.add(signature)
            file_sentences.append(sentence)
        grouped_sentences[xml_file] = file_sentences

    ordered_files = sorted(grouped_sentences)
    rng = random.Random(args.seed)
    rng.shuffle(ordered_files)
    split = int(len(ordered_files) * (1 - args.test_size))
    train_files = ordered_files[:split]
    test_files = ordered_files[split:]
    train_sentences = [sentence for path in train_files for sentence in grouped_sentences[path]]
    test_sentences = [sentence for path in test_files for sentence in grouped_sentences[path]]

    if args.max_records > 0:
        if len(train_sentences) > int(args.max_records * (1 - args.test_size)):
            train_sentences = rng.sample(
                train_sentences, int(args.max_records * (1 - args.test_size))
            )
        remaining_test = max(args.max_records - len(train_sentences), 0)
        if len(test_sentences) > remaining_test:
            test_sentences = rng.sample(test_sentences, remaining_test)

    entity_train = [sentence for sentence in train_sentences if _has_entity(sentence)]
    o_only_train = [sentence for sentence in train_sentences if not _has_entity(sentence)]
    o_only_limit = min(len(o_only_train), round(len(entity_train) * args.train_o_ratio))
    if o_only_limit < len(o_only_train):
        o_only_train = rng.sample(o_only_train, o_only_limit)
    train_sentences = entity_train + o_only_train
    rng.shuffle(train_sentences)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (("train.json", train_sentences), ("test.json", test_sentences)):
        (output_dir / name).write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"{name}: {len(records)} câu")
    print(f"Tong: {len(train_sentences) + len(test_sentences)} cau tu {len(xml_files)} van ban")


if __name__ == "__main__":
    main()
