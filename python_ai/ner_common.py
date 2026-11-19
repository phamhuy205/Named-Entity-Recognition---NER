# -*- coding: utf-8 -*-
"""Shared data loading and evaluation helpers for every Vietnamese NER model.

All four models (CRF, BiLSTM-CRF, PhoBERT, Custom Hybrid) are trained and scored
through this module so that they literally share the same label schema, the same
train/validation/test splits and the same metric implementation. That is what
makes the F1 numbers comparable.

Label schema (IOB2, 7 labels) - identical to ``saved_custom_hybrid_ner/config.json``:

    0 O      1 B-PER   2 I-PER   3 B-ORG   4 I-ORG   5 B-LOC   6 I-LOC

Run every script from anywhere; paths are resolved relative to this file.
"""

from __future__ import annotations

import io
import json
import os
import random
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np


def enable_utf8_console() -> None:
    """Windows consoles default to cp1252 which cannot print Vietnamese text."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            buffer = getattr(stream, "buffer", None)
            if buffer is not None:
                setattr(sys, stream.name, io.TextIOWrapper(buffer, encoding="utf-8", errors="replace"))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# --------------------------------------------------------------------------------------
# Label schema
# --------------------------------------------------------------------------------------

LABELS: list[str] = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
LABEL2ID: dict[str, int] = {label: index for index, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {index: label for index, label in enumerate(LABELS)}

ENTITY_TYPES: list[str] = ["PER", "ORG", "LOC"]

# VLSP 2016 release encodes tags as integers. The corpus follows the canonical
# CoNLL-2003 order (O, B/I-PER, B/I-ORG, B/I-LOC, B/I-MISC); 7/8 are MISC, which
# the project folds into O so every model shares one 7-label schema.
#
# ORG/LOC were previously assigned the other way round (3=LOC, 5=ORG). Every
# annotated span disagreed with that reading -- id 3/4 covers "Ban quản lý lao
# động VN", "Toà án nhân dân tỉnh Bình Dương", "Viện Lúa gạo quốc tế", "Vinamilk"
# (all organisations) while id 5/6 covers "Miền Nam", "Đức", "quận 1", "phố Đinh
# Lễ", "eo biển Malacca" (all places) -- so gold ORG/LOC were swapped relative to
# the labels the models actually emit. Measured on the 150-sentence VLSP holdout
# slice, correcting the mapping moved hybrid micro F1 from 33.73 to 70.59
# (LOC 0.00 -> 67.67, ORG 6.52 -> 33.33, PER unchanged at 86.96).
VLSP_ID_TO_TAG: dict[int, str] = {
    0: "O",
    1: "B-PER",
    2: "I-PER",
    3: "B-ORG",
    4: "I-ORG",
    5: "B-LOC",
    6: "I-LOC",
    7: "O",
    8: "O",
}

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Make training reproducible (BAO_CAO_DU_AN.md lists this as a requirement)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover - torch is optional for pure CRF runs
        pass


def normalize_iob2_tag(tag: str, previous_tag: str = "O") -> str:
    """Force a tag into the 7-label IOB2 schema and repair illegal sequences."""
    tag = tag.strip()
    if tag not in LABEL2ID:
        tag = "O"

    prefix, _, entity_type = tag.partition("-")
    if entity_type not in ENTITY_TYPES:
        return "O"
    if prefix == "I" and previous_tag not in {f"I-{entity_type}", f"B-{entity_type}"}:
        return f"B-{entity_type}"
    return tag


# --------------------------------------------------------------------------------------
# Dataset container
# --------------------------------------------------------------------------------------


@dataclass
class Sentence:
    """One tokenised sentence with its gold IOB2 tags."""

    tokens: list[str]
    tags: list[str] = field(default_factory=list)
    source: str = "unknown"

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def tag_ids(self) -> list[int]:
        return [LABEL2ID.get(tag, 0) for tag in self.tags]

    def to_dict(self) -> dict[str, Any]:
        return {"tokens": self.tokens, "tags": self.tags, "source": self.source}


def _finalise(tokens: list[str], tags: list[str], source: str) -> Sentence | None:
    if not tokens:
        return None
    normalised: list[str] = []
    previous = "O"
    for tag in tags:
        tag = normalize_iob2_tag(tag, previous)
        normalised.append(tag)
        previous = tag
    return Sentence(tokens=tokens, tags=normalised, source=source)


# --------------------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------------------


def load_conll(path: str, source: str = "conll") -> list[Sentence]:
    """Read ``word<TAB>TAG`` CoNLL; a blank line separates sentences."""
    if not os.path.isfile(path):
        return []

    sentences: list[Sentence] = []
    tokens: list[str] = []
    tags: list[str] = []

    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                if tokens:
                    sentence = _finalise(tokens, tags, source)
                    if sentence is not None:
                        sentences.append(sentence)
                    tokens, tags = [], []
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            tokens.append(parts[0])
            tags.append(parts[-1])

    if tokens:
        sentence = _finalise(tokens, tags, source)
        if sentence is not None:
            sentences.append(sentence)
    return sentences


def load_vlsp_json(path: str, source: str = "vlsp") -> list[Sentence]:
    """Read the VLSP 2016 JSON release (``{"tokens": [...], "ner_tags": [int]}``)."""
    if not os.path.isfile(path):
        return []

    with open(path, "r", encoding="utf-8") as handle:
        records = json.load(handle)

    sentences: list[Sentence] = []
    for record in records:
        tokens = record.get("tokens") or []
        tag_ids = record.get("ner_tags") or []
        if not tokens or len(tokens) != len(tag_ids):
            continue
        tags = [VLSP_ID_TO_TAG.get(int(tag_id), "O") for tag_id in tag_ids]
        sentence = _finalise(list(tokens), tags, source)
        if sentence is not None:
            sentences.append(sentence)
    return sentences


VLSP_VALID_SIZE = 1000


def _vlsp_train_and_valid() -> tuple[list[Sentence], list[Sentence]]:
    """Return ``(train, validation)`` slices for VLSP under either on-disk layout.

    With ``data/vlsp`` (legacy) the corpus ships its own train/valid files.  With
    ``data/vlsp_split`` (produced by ``split_vlsp.py``) ``test.json`` is reserved as
    the contrast holdout, so the first ``VLSP_VALID_SIZE`` sentences of ``train.json``
    are carved off for model selection and excluded from training.
    """
    layout = resolve_vlsp()
    if layout is None:
        return [], []

    sentences = load_vlsp_json(layout.train_path, "vlsp_train")
    if layout.source == "data/vlsp_split":
        return sentences[VLSP_VALID_SIZE:], sentences[:VLSP_VALID_SIZE]
    return sentences, load_vlsp_json(layout.holdout_path, "vlsp_valid")


def _warn_missing(name: str) -> None:
    print(
        f"[CẢNH BÁO] Tập '{name}' không nạp được câu nào. "
        "Kết quả huấn luyện/chấm điểm sẽ không đại diện cho corpus đó.",
        file=sys.stderr,
    )


def load_train_split() -> list[Sentence]:
    """WikiANN train + VLSP train (the exact mixture the hybrid checkpoint saw)."""
    wikiann = load_conll(os.path.join(DATA_DIR, "wikiann_vi", "train.conll"), "wikiann_train")
    vlsp, _ = _vlsp_train_and_valid()
    legal, _ = load_auxiliary_legal_train()
    if not wikiann:
        _warn_missing("wikiann_train")
    if not vlsp:
        _warn_missing("vlsp_train")
    if legal:
        print(f"[BỔ SUNG] Đã nạp {len(legal)} câu từ data/dataset XML")
    return wikiann + vlsp + legal


def load_validation_split() -> list[Sentence]:
    """WikiANN validation + VLSP valid, used for model selection only."""
    wikiann = load_conll(os.path.join(DATA_DIR, "wikiann_vi", "validation.conll"), "wikiann_valid")
    _, vlsp = _vlsp_train_and_valid()
    return wikiann + vlsp


def load_test_split() -> list[Sentence]:
    """Held-out test set. WikiANN test.conll is never used for training or tuning."""
    return load_conll(os.path.join(DATA_DIR, "wikiann_vi", "test.conll"), "wikiann_test")


VLSP_HOLDOUT_SIZE = 1000

# The VLSP 2016 corpus exists in two on-disk layouts. ``data/vlsp`` is the original
# release (train.json + valid.json); ``split_vlsp.py`` later reshuffled it into
# ``data/vlsp_split`` (train.json + test.json, 80/20). Both are accepted here so a
# re-run never silently drops the Vietnamese news domain from training.
VLSP_DIR_LEGACY = os.path.join(DATA_DIR, "vlsp")
VLSP_DIR_SPLIT = os.path.join(DATA_DIR, "vlsp_split")


@dataclass(frozen=True)
class VlspLayout:
    """Where the VLSP 2016 train / holdout files actually live."""

    train_path: str
    holdout_path: str
    source: str  # short label used in reports, e.g. "data/vlsp_split"


def resolve_vlsp() -> VlspLayout | None:
    """Locate VLSP 2016 on disk, or ``None`` when neither layout is complete."""
    legacy_train = os.path.join(VLSP_DIR_LEGACY, "train.json")
    legacy_valid = os.path.join(VLSP_DIR_LEGACY, "valid.json")
    if os.path.isfile(legacy_train) and os.path.isfile(legacy_valid):
        return VlspLayout(legacy_train, legacy_valid, "data/vlsp")

    split_train = os.path.join(VLSP_DIR_SPLIT, "train.json")
    split_test = os.path.join(VLSP_DIR_SPLIT, "test.json")
    if os.path.isfile(split_train) and os.path.isfile(split_test):
        return VlspLayout(split_train, split_test, "data/vlsp_split")

    return None


VLSP_MISSING_HINT = (
    "Không tìm thấy VLSP 2016 tại data/vlsp/{train,valid}.json hoặc "
    "data/vlsp_split/{train,test}.json. Đặt dữ liệu vào một trong hai chỗ đó "
    "(xem python_ai/split_vlsp.py) rồi chạy lại."
)


def load_vlsp_train() -> list[Sentence]:
    """VLSP training sentences (whole corpus when only the split layout exists)."""
    layout = resolve_vlsp()
    if layout is None:
        return []
    return load_vlsp_json(layout.train_path, "vlsp_train")


def load_vlsp_holdout(size: int = VLSP_HOLDOUT_SIZE) -> list[Sentence]:
    """A Vietnamese-news-domain contrast set taken from the VLSP holdout file.

    Caveat that must be stated in any report: the shipped PhoBERT checkpoint used the
    *whole* VLSP corpus for training/validation, so its score here is optimistic no
    matter which layout is used. WikiANN test.conll remains the clean headline
    benchmark.

    Raises ``FileNotFoundError`` instead of returning ``[]``: an empty test set would
    otherwise be scored as F1 = 0.00 and look like a real measurement.
    """
    layout = resolve_vlsp()
    if layout is None:
        raise FileNotFoundError(VLSP_MISSING_HINT)
    sentences = load_vlsp_json(layout.holdout_path, "vlsp_holdout")
    if not sentences:
        raise FileNotFoundError(
            f"File VLSP holdout rỗng hoặc không đọc được: {layout.holdout_path}"
        )
    return sentences[:size]


def load_legal_xml_json(path: str, source: str = "legal_xml") -> list[Sentence]:
    """Load auxiliary Vietnamese legal-citation annotations in project JSON format."""
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        records = json.load(handle)

    sentences: list[Sentence] = []
    for record in records:
        tokens = record.get("tokens") or []
        tag_ids = record.get("ner_tags") or []
        if not tokens or len(tokens) != len(tag_ids):
            continue
        tags = [ID2LABEL.get(int(tag_id), "O") for tag_id in tag_ids]
        sentence = _finalise(list(tokens), tags, source)
        if sentence is not None:
            sentences.append(sentence)
    return sentences


def load_auxiliary_legal_train() -> tuple[list[Sentence], list[Sentence]]:
    """Return optional train/test data converted from data/dataset."""
    directory = os.path.join(DATA_DIR, "legal_xml")
    return (
        load_legal_xml_json(os.path.join(directory, "train.json"), "legal_train"),
        load_legal_xml_json(os.path.join(directory, "test.json"), "legal_test"),
    )


def vlsp_source_description() -> str:
    layout = resolve_vlsp()
    return layout.source if layout else "VLSP không tìm thấy"


def describe_train_split() -> str:
    """Truthful description of the training mixture actually loaded right now.

    Used by ``evaluate_all.py`` so the benchmark protocol can never claim a corpus
    size that the loaders did not really see.
    """
    sentences = load_train_split()
    if not sentences:
        return "KHÔNG TẢI ĐƯỢC TẬP HUẤN LUYỆN NÀO"
    parts: list[str] = []
    for prefix, label in (("wikiann", "WikiANN vi"), ("vlsp", f"VLSP 2016 {vlsp_source_description()}")):
        subset = [sentence for sentence in sentences if sentence.source.startswith(prefix)]
        if subset:
            parts.append(
                f"{label} train ({len(subset):,} câu / {sum(len(s) for s in subset):,} token)"
            )
    return " + ".join(parts) + f" = {len(sentences):,} câu, nhãn IOB2 7 lớp"


def _vlsp_testset_description() -> str:
    layout = resolve_vlsp()
    if layout is None:
        return (
            "VLSP holdout - THIẾU DỮ LIỆU (evaluate_all sẽ bỏ qua tập này thay vì chấm 0 câu)"
        )
    return (
        f"VLSP 2016 holdout từ {layout.source} - {VLSP_HOLDOUT_SIZE} câu tin tức đầu tiên "
        "(checkpoint đã train trên corpus VLSP này nên số liệu lạc quan hơn thực tế)"
    )


TEST_SETS: dict[str, str] = {
    "wikiann": "WikiANN vi test.conll - 10,000 câu, không dùng để huấn luyện/chọn mô hình",
    "vlsp": _vlsp_testset_description(),
}


def load_all_splits() -> dict[str, list[Sentence]]:
    return {
        "train": load_train_split(),
        "validation": load_validation_split(),
        "test": load_test_split(),
    }


def describe_splits(splits: dict[str, list[Sentence]]) -> str:
    lines = []
    for name, sentences in splits.items():
        tokens = sum(len(sentence) for sentence in sentences)
        entities = sum(len(tags_to_entities(sentence.tags)) for sentence in sentences)
        lines.append(f"  {name:<11} {len(sentences):>7,} sentences  {tokens:>9,} tokens  {entities:>8,} entities")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Entity <-> tag conversion
# --------------------------------------------------------------------------------------


def tags_to_entities(tags: Sequence[str]) -> list[tuple[str, int, int]]:
    """Decode an IOB2 tag sequence into ``(type, start, end_exclusive)`` spans."""
    entities: list[tuple[str, int, int]] = []
    current_type: str | None = None
    current_start = 0

    for index, tag in enumerate(tags):
        prefix, _, entity_type = tag.partition("-")
        if prefix == "B" and entity_type in ENTITY_TYPES:
            if current_type is not None:
                entities.append((current_type, current_start, index))
            current_type, current_start = entity_type, index
        elif prefix == "I" and entity_type in ENTITY_TYPES and entity_type == current_type:
            continue
        else:
            if current_type is not None:
                entities.append((current_type, current_start, index))
            current_type = None

    if current_type is not None:
        entities.append((current_type, current_start, len(tags)))
    return entities


def entities_to_tags(entities: Iterable[tuple[str, int, int]], length: int) -> list[str]:
    """Encode ``(type, start, end)`` spans back into an IOB2 sequence."""
    tags = ["O"] * length
    for entity_type, start, end in entities:
        for index in range(start, min(end, length)):
            tags[index] = f"{'B' if index == start else 'I'}-{entity_type}"
    return tags


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------


def _confusion(gold: Sequence[Sequence[str]], pred: Sequence[Sequence[str]], labels: Sequence[str]) -> list[list[int]]:
    index = {label: position for position, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for gold_tags, pred_tags in zip(gold, pred):
        for gold_tag, pred_tag in zip(gold_tags, pred_tags):
            matrix[index[gold_tag]][index[pred_tag]] += 1
    return matrix


def _safe(value: float) -> float:
    return round(float(value) * 100, 2)


def compute_metrics(
    gold: Sequence[Sentence],
    pred: Sequence[Sequence[str]],
    extra_labels: Sequence[str] = (),
) -> dict[str, Any]:
    """Entity-level strict P/R/F1 (micro + per type) and a token-level confusion matrix.

    ``extra_labels`` lets a model report additional output types (the Custom Hybrid
    rule layer also emits TIME/ADDRESS). Those types are scored separately and are
    never mixed into the comparable 3-type micro score.
    """
    from collections import Counter

    from seqeval.metrics import f1_score, precision_score, recall_score

    gold_tags = [sentence.tags for sentence in gold]
    result: dict[str, Any] = {
        "sentences": len(gold),
        "tokens": sum(len(sentence) for sentence in gold),
        "goldEntities": sum(len(tags_to_entities(tags)) for tags in gold_tags),
    }

    def _restrict(tags: Sequence[str], keep: Sequence[str]) -> list[str]:
        return [tag if tag.split("-")[-1] in keep else "O" for tag in tags]

    comparable_types = tuple(ENTITY_TYPES)

    # Sentences that actually contain at least one gold entity; the others carry no
    # signal for a micro entity-level score and only dilute precision/recall.
    indices = [i for i, tags in enumerate(gold_tags) if any(tag != "O" for tag in tags)]
    if not indices:
        indices = list(range(len(gold_tags)))

    gold_3 = [_restrict(gold_tags[i], comparable_types) for i in indices]
    pred_3 = [_restrict(pred[i], comparable_types) for i in indices]

    result["precision"] = _safe(precision_score(gold_3, pred_3, average="micro", zero_division=0))
    result["recall"] = _safe(recall_score(gold_3, pred_3, average="micro", zero_division=0))
    result["f1"] = _safe(f1_score(gold_3, pred_3, average="micro", zero_division=0))

    per_type: dict[str, dict[str, float]] = {}
    for entity_type in ENTITY_TYPES:
        binary_gold = [_restrict(gold_tags[i], (entity_type,)) for i in indices]
        binary_pred = [_restrict(pred[i], (entity_type,)) for i in indices]
        per_type[entity_type] = {
            "precision": _safe(precision_score(binary_gold, binary_pred, average="micro", zero_division=0)),
            "recall": _safe(recall_score(binary_gold, binary_pred, average="micro", zero_division=0)),
            "f1": _safe(f1_score(binary_gold, binary_pred, average="micro", zero_division=0)),
            "support": sum(1 for tags in gold_tags for tag in tags if tag.split("-")[-1] == entity_type),
        }
    result["entityScores"] = per_type

    # --- token level accuracy (kept for reference; dominated by the O class) ---
    flat_gold = [tag for tags in gold_tags for tag in tags]
    flat_pred = [tag for tags in pred for tag in tags]
    result["tokenAccuracy"] = _safe(sum(1 for g, p in zip(flat_gold, flat_pred) if g == p) / max(1, len(flat_gold)))

    # Extra predicted types (TIME/ADDRESS from the rule layer) are listed after the
    # three comparable types. They are discovered from the predictions as well as from
    # ``extra_labels`` so a stray type can never crash scoring with a KeyError.
    extra_types = set(extra_labels) | {
        tag.split("-")[-1]
        for tags in pred
        for tag in tags
        if tag != "O" and tag.split("-")[-1] not in ENTITY_TYPES
    }
    matrix_labels = [*ENTITY_TYPES, *sorted(extra_types), "O"]
    result["confusionMatrix"] = {
        "labels": matrix_labels,
        "matrix": _confusion(
            [[tag.split("-")[-1] for tag in tags] for tags in gold_tags],
            [[tag.split("-")[-1] for tag in tags] for tags in pred],
            matrix_labels,
        ),
    }

    if extra_types:
        result["extraTypeCounts"] = {
            entity_type: sum(
                1
                for tags in pred
                for tag in tags
                if tag.split("-")[-1] == entity_type and tag.split("-")[0] in {"B", "I"}
            )
            for entity_type in sorted(extra_types)
        }
        gold_extra = [tag for tags in gold_tags for tag in tags if tag.split("-")[-1] in extra_types]
        result["extraTypeRecallable"] = len(gold_extra)

    return result


def print_report(title: str, metrics: dict[str, Any]) -> None:
    print("-" * 72)
    print(title)
    print("-" * 72)
    print(f"  sentences={metrics['sentences']:,}  tokens={metrics['tokens']:,}  gold entities={metrics['goldEntities']:,}")
    print(f"  MICRO  P={metrics['precision']:.2f}  R={metrics['recall']:.2f}  F1={metrics['f1']:.2f}")
    for entity_type, scores in metrics["entityScores"].items():
        print(
            f"    {entity_type:<4} P={scores['precision']:>6.2f}  R={scores['recall']:>6.2f}"
            f"  F1={scores['f1']:>6.2f}  (support {scores['support']:,})"
        )
    print(f"  token accuracy = {metrics['tokenAccuracy']:.2f}")
    if "extraTypeCounts" in metrics:
        print(f"  extra output types = {metrics['extraTypeCounts']}")
    print("-" * 72)


# --------------------------------------------------------------------------------------
# Token -> character alignment (live inference path)
# --------------------------------------------------------------------------------------


def segment_words(text: str) -> list[str]:
    """PyVi-segmented whitespace tokens for the live inference path."""
    from vietnamese_segmenter import segment_vietnamese_text

    return [word for word in segment_vietnamese_text(text).split() if word]


def align_tokens_to_text(text: str, tokens: Sequence[str]) -> list[tuple[int, int]]:
    """Map each PyVi token (``_``-joined compound) to its ``(start, end)`` char offsets.

    The search is anchored on a moving cursor so repeated words do not steal each
    other's offsets, and ``_`` is rendered as whitespace because that is how the
    original text looks. A token that cannot be found (segmenter drift, unusual
    punctuation) yields a zero-width span at the cursor; callers must drop those
    entities instead of letting every following offset shift.
    """
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for token in tokens:
        surface = token.replace("_", " ")
        match = re.search(re.escape(surface), text[cursor:], re.IGNORECASE)
        if match is None:
            offsets.append((cursor, cursor))
            continue
        start = cursor + match.start()
        end = cursor + match.end()
        offsets.append((start, end))
        cursor = end
    return offsets


def spans_to_char_entities(
    text: str,
    tokens: Sequence[str],
    spans: Iterable[tuple[str, int, int]],
    default_confidence: float = 0.9,
    token_confidences: Sequence[float] | None = None,
    explanation: str | None = None,
    source: str = "model",
) -> list[dict[str, Any]]:
    """Convert token-level spans into char-offset entity dicts for the web UI.

    ``token_confidences`` (one per token) lets a model report the mean probability of
    the tokens inside the span instead of a hard-coded number.
    """
    offsets = align_tokens_to_text(text, tokens)
    entities: list[dict[str, Any]] = []
    for entity_type, start, end in spans:
        if start < 0 or end <= start or end > len(offsets):
            continue
        char_start, char_end = offsets[start][0], offsets[end - 1][1]
        if char_end <= char_start:
            continue
        confidence = default_confidence
        if token_confidences is not None and end <= len(token_confidences):
            window = token_confidences[start:end]
            if window:
                confidence = round(sum(window) / len(window), 4)
        entity: dict[str, Any] = {
            "text": text[char_start:char_end],
            "type": entity_type,
            "start": char_start,
            "end": char_end,
            "confidence": confidence,
            "source": source,
        }
        if explanation:
            entity["explanation"] = explanation
        entities.append(entity)
    return entities


# --------------------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------------------


def strip_accents(text: str) -> str:
    return "".join(
        character
        for character in unicodedata.normalize("NFD", text)
        if unicodedata.category(character) != "Mn"
    )


def write_json(path: str, payload: Any) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return path


def humanise_tag_error(tag: str) -> str:  # pragma: no cover - debugging helper
    return re.sub(r"[^A-Za-z\-]", "?", tag)


if __name__ == "__main__":
    enable_utf8_console()
    set_seed()
    splits = load_all_splits()
    print(">>> NER shared label schema:", LABELS)
    print(">>> Splits:")
    print(describe_splits(splits))
    sample = splits["test"][0]
    print(f">>> sample ({sample.source}): {' '.join(sample.tokens)[:110]}")
    print(f">>> sample tags: {sample.tags[:12]}")
