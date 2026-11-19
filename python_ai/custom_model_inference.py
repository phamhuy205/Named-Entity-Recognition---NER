# -*- coding: utf-8 -*-
"""Inference for the locally fine-tuned Vietnamese NER checkpoint."""

from __future__ import annotations

import os
import re
from typing import Any

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from custom_hybrid_model import CustomVietnameseNER
from vietnamese_segmenter import segment_vietnamese_text


class CustomCheckpointNER:
    """PhoBERT token classifier plus the project's expert rule layer."""

    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = checkpoint_dir
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=False)
        self.model = AutoModelForTokenClassification.from_pretrained(checkpoint_dir)
        self.model.eval()
        self.rules = CustomVietnameseNER(use_neural_backbone=False)

    def _word_offsets(self, text: str, words: list[str]) -> list[tuple[int, int]]:
        offsets = []
        cursor = 0
        for word in words:
            surface = word.replace("_", " ")
            match = re.search(re.escape(surface), text[cursor:], re.IGNORECASE)
            if match is None:
                offsets.append((cursor, cursor))
                continue
            start = cursor + match.start()
            end = cursor + match.end()
            offsets.append((start, end))
            cursor = end
        return offsets

    def _predict_words(self, words: list[str]) -> list[dict[str, Any]]:
        pieces: list[str] = []
        piece_word_indices: list[int] = []
        for word_index, word in enumerate(words):
            word_pieces = self.tokenizer.tokenize(word) or [self.tokenizer.unk_token]
            pieces.extend(word_pieces)
            piece_word_indices.extend([word_index] * len(word_pieces))

        max_length = 256 - self.tokenizer.num_special_tokens_to_add(pair=False)
        pieces = pieces[:max_length]
        piece_word_indices = piece_word_indices[:max_length]
        token_ids = self.tokenizer.convert_tokens_to_ids(pieces)
        input_ids = self.tokenizer.build_inputs_with_special_tokens(token_ids)
        input_tensor = torch.tensor([input_ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_tensor)

        with torch.inference_mode():
            output = self.model(input_ids=input_tensor, attention_mask=attention_mask)
        probabilities = torch.softmax(output.logits[0], dim=-1)
        predicted_ids = probabilities.argmax(dim=-1).tolist()[1 : 1 + len(pieces)]
        confidences = probabilities.max(dim=-1).values.tolist()[1 : 1 + len(pieces)]

        word_labels: list[tuple[str, float] | None] = [None] * len(words)
        for piece_index, word_index in enumerate(piece_word_indices):
            if word_labels[word_index] is None:
                label_id = predicted_ids[piece_index]
                label = self.model.config.id2label.get(label_id, "O")
                word_labels[word_index] = (label, float(confidences[piece_index]))

        entities: list[dict[str, Any]] = []
        current_type = None
        current_start = 0
        current_end = 0
        current_confidences: list[float] = []

        def flush() -> None:
            nonlocal current_type, current_start, current_end, current_confidences
            if current_type is not None:
                entities.append({
                    "type": current_type,
                    "word_start": current_start,
                    "word_end": current_end,
                    "confidence": sum(current_confidences) / len(current_confidences),
                })
            current_type = None
            current_confidences = []

        for index, label_data in enumerate(word_labels):
            label, confidence = label_data or ("O", 0.0)
            prefix, _, entity_type = label.partition("-")
            if prefix == "B" or (prefix == "I" and entity_type != current_type):
                flush()
                current_type = entity_type
                current_start = index
                current_end = index
                current_confidences = [confidence]
            elif prefix == "I" and entity_type == current_type:
                current_end = index
                current_confidences.append(confidence)
            else:
                flush()
        flush()
        return entities

    def predict(self, text: str) -> list[dict[str, Any]]:
        segmented_words = [word for word in segment_vietnamese_text(text).split() if word]
        offsets = self._word_offsets(text, segmented_words)
        entities: list[dict[str, Any]] = []

        for item in self._predict_words(segmented_words):
            start = offsets[item["word_start"]][0]
            end = offsets[item["word_end"]][1]
            if end <= start:
                continue
            entities.append({
                "text": text[start:end],
                "type": item["type"],
                "start": start,
                "end": end,
                "confidence": round(item["confidence"], 4),
                "explanation": "Checkpoint PhoBERT fine-tune nhận diện bằng ngữ cảnh token tiếng Việt.",
            })

        for rule_entity in self.rules.extract_entities(text):
            if not any(not (rule_entity["end"] <= item["start"] or rule_entity["start"] >= item["end"]) for item in entities):
                entities.append(rule_entity)

        return sorted(entities, key=lambda item: item["start"])


_predictor: CustomCheckpointNER | None = None
_predictor_path: str | None = None


def predict_with_checkpoint(text: str, model_type: str) -> list[dict[str, Any]] | None:
    """Return checkpoint predictions, or None when the checkpoint is not trained yet."""
    global _predictor, _predictor_path
    checkpoint_dir = os.environ.get("CUSTOM_MODEL_DIR", "./saved_custom_hybrid_ner")
    if model_type not in {"custom_hybrid", "phobert"} or not os.path.isdir(checkpoint_dir):
        return None
    try:
        if _predictor is None or _predictor_path != checkpoint_dir:
            _predictor = CustomCheckpointNER(checkpoint_dir)
            _predictor_path = checkpoint_dir
        return _predictor.predict(text)
    except Exception as error:
        print(f"[WARN] Không thể load checkpoint {checkpoint_dir}: {error}")
        return None
