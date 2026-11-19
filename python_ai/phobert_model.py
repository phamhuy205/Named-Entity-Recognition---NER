# -*- coding: utf-8 -*-
"""PhoBERT token-classification wrappers around the locally fine-tuned checkpoint.

Two model types are exposed, and they share one checkpoint:

``phobert``         the fine-tuned Transformer alone (subword -> word alignment, argmax)
``custom_hybrid``   the same Transformer plus the project's expert rule layer, which
                    contributes any rule/gazetteer span that does not overlap a
                    neural prediction

Reporting the pair separately is what measures the actual contribution of the rule
layer instead of claiming it in prose.

Usage:
    python phobert_model.py evaluate           # score both variants on the test split
    python phobert_model.py evaluate --max-sentences 200
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Sequence

import torch

import ner_common as nc
from ner_common import Sentence

DEFAULT_CHECKPOINT_DIR = os.path.join(nc.BASE_DIR, "saved_custom_hybrid_ner")
MAX_LENGTH = 256


class PhoBertTagger:
    """Fine-tuned PhoBERT-base-v2 token classifier, word-level decoding."""

    model_type = "phobert"
    display_name = "PhoBERT-base-v2 (fine-tuned)"
    architecture = "RoBERTa 12-layer 135M + BPE subwords, token classification head"
    uses_rules = False

    def __init__(self, checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR, max_length: int = MAX_LENGTH):
        self.checkpoint_dir = checkpoint_dir
        self.max_length = max_length
        self._tokenizer = None
        self._model = None
        self._session = None  # optional onnxruntime session, set by _load_onnx_session
        self._onnx_path: str | None = None
        self._rules = None
        self._id2label: dict[int, str] = {}
        self.rule_hits: dict[str, int] = {}
        self.metrics: dict[str, Any] | None = None

    def describe_runtime(self) -> dict[str, Any]:
        """Which backend actually serves the weights (PyTorch or ONNX) + its file."""
        return {
            "backend": "onnxruntime" if self._session is not None else "pytorch",
            "onnxPath": self._onnx_path,
        }

    # -- lazy loading --------------------------------------------------------------
    @property
    def is_trained(self) -> bool:
        return os.path.isfile(os.path.join(self.checkpoint_dir, "config.json")) and os.path.isfile(
            os.path.join(self.checkpoint_dir, "model.safetensors")
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._session is not None:
            return
        if not self.is_trained:
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint PhoBERT tại {self.checkpoint_dir}. "
                "Hãy chạy: python train_phobert.py 3"
            )
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_dir, use_fast=False)
        self._id2label = self._read_id2label()
        self._load_onnx_session()

        if self._session is not None:
            print(f">>> Dùng ONNX Runtime với {self._onnx_path}", flush=True)
            return

        self._model = AutoModelForTokenClassification.from_pretrained(self.checkpoint_dir)
        self._model.eval()
        self._id2label = {
            int(index): label for index, label in self._model.config.id2label.items()
        }

    def _read_id2label(self) -> dict[int, str]:
        """Label map read from the checkpoint config (works for ONNX-only runs)."""
        config_path = os.path.join(self.checkpoint_dir, "config.json")
        with open(config_path, "r", encoding="utf-8") as handle:
            raw = json.load(handle).get("id2label", {})
        return {int(index): label for index, label in raw.items()}

    def _onnx_candidates(self) -> list[str]:
        return [
            os.path.join(self.checkpoint_dir, "phobert_ner_quantized.onnx"),
            os.path.join(self.checkpoint_dir, "phobert_ner.onnx"),
        ]

    def _load_onnx_session(self) -> None:
        """Use an exported ONNX graph when one exists next to the checkpoint.

        Set ``NER_DISABLE_ONNX=1`` to force the PyTorch path. Without an exported
        file this is a no-op, so the serving path keeps working exactly as before.
        """
        self._session = None
        self._onnx_path = None
        if os.environ.get("NER_DISABLE_ONNX") == "1":
            return
        try:
            import onnxruntime as ort
        except ImportError:
            return
        for candidate in self._onnx_candidates():
            if os.path.isfile(candidate):
                self._session = ort.InferenceSession(candidate, providers=["CPUExecutionProvider"])
                self._onnx_path = candidate
                return

    def _forward_logits(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self._session is not None:
            import numpy as np

            outputs = self._session.run(
                ["logits"],
                {
                    "input_ids": input_ids.cpu().numpy().astype("int64"),
                    "attention_mask": attention_mask.cpu().numpy().astype("int64"),
                },
            )
            return torch.from_numpy(outputs[0])
        return self._model(input_ids=input_ids, attention_mask=attention_mask).logits

    def _ensure_rules(self):
        if self._rules is None and self.uses_rules:
            from custom_hybrid_model import CustomVietnameseNER

            self._rules = CustomVietnameseNER(use_neural_backbone=False)
        return self._rules

    # -- tokenisation --------------------------------------------------------------
    def _word_pieces(self, tokens: Sequence[str]) -> tuple[list[str], list[int]]:
        pieces: list[str] = []
        owners: list[int] = []
        for index, token in enumerate(tokens):
            # The corpora store multi-syllable words with "_" (PyVi style); BPE expects spaces.
            fragments = token.split("_") if "_" in token else [token]
            for fragment in fragments:
                word_pieces = self._tokenizer.tokenize(fragment) or [self._tokenizer.unk_token]
                pieces.extend(word_pieces)
                owners.extend([index] * len(word_pieces))
        return pieces, owners

    # -- inference -----------------------------------------------------------------
    @torch.inference_mode()
    def _predict_batch(
        self, sentences: Sequence[Sentence], batch_size: int = 16, progress: bool = False
    ) -> list[tuple[list[str], list[float]]]:
        """One forward pass per batch, returning ``(word_tags, word_confidences)``.

        ``word_confidences`` are the softmax probabilities of the winning label, taken
        from the first BPE piece of each word. They are real numbers, never a constant.
        """
        self._ensure_loaded()
        content_limit = self.max_length - self._tokenizer.num_special_tokens_to_add(pair=False)
        predictions: list[tuple[list[str], list[float]]] = []

        for start in range(0, len(sentences), batch_size):
            batch = sentences[start : start + batch_size]
            encoded = []
            for sentence in batch:
                pieces, owners = self._word_pieces(sentence.tokens)
                encoded.append((pieces[:content_limit], owners[:content_limit]))

            width = max(len(pieces) for pieces, _ in encoded) + 2
            input_ids = torch.full((len(batch), width), self._tokenizer.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, (pieces, _) in enumerate(encoded):
                ids = self._tokenizer.convert_tokens_to_ids(pieces)
                sequence = self._tokenizer.build_inputs_with_special_tokens(ids)
                input_ids[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
                attention_mask[row, : len(sequence)] = 1

            logits = self._forward_logits(input_ids, attention_mask)
            best = logits.argmax(dim=-1)
            confidence = torch.softmax(logits, dim=-1).max(dim=-1).values

            for row, (sentence, (pieces, owners)) in enumerate(zip(batch, encoded)):
                word_labels: list[str | None] = [None] * len(sentence)
                word_confidences: list[float] = [0.0] * len(sentence)
                for position in range(len(pieces)):
                    owner = owners[position]
                    if word_labels[owner] is None:
                        index = position + 1
                        word_labels[owner] = self._id2label.get(int(best[row, index].item()), "O")
                        word_confidences[owner] = float(confidence[row, index].item())
                tags = _repair_tags(word_labels)
                predictions.append((tags, word_confidences))

            if progress and (start // batch_size) % 20 == 0:
                print(f"    {min(start + batch_size, len(sentences)):,}/{len(sentences):,} sentences", flush=True)

        return predictions

    def predict_tags(self, sentences: Sequence[Sentence], batch_size: int = 16, progress: bool = False) -> list[list[str]]:
        """Word-level IOB2 tags (rule layer applied when ``uses_rules`` is set)."""
        outputs: list[list[str]] = []
        for sentence, (tags, _) in zip(sentences, self._predict_batch(sentences, batch_size, progress)):
            outputs.append(self._apply_rules(sentence, tags) if self.uses_rules else tags)
        return outputs

    # -- rule layer ----------------------------------------------------------------
    def _apply_rules(self, sentence: Sentence, tags: list[str]) -> list[str]:
        """Union the rule layer into the neural output with span refinement.
        
        Cải tiến: Rule span dài hơn neural span → THAY THẾ thay vì chỉ bổ sung.
        """
        rules = self._ensure_rules()
        if rules is None:
            return tags

        surface_parts = [token.replace("_", " ") for token in sentence.tokens]
        surface = " ".join(surface_parts)
        char_to_token: list[int] = []
        for index, part in enumerate(surface_parts):
            if index:
                char_to_token.append(-1)  # Separator space between words.
            char_to_token.extend([index] * len(part))

        neural_spans = list(nc.tags_to_entities(tags))
        
        # Convert neural spans to entity dicts
        neural_entities = []
        for entity_type, start, end in neural_spans:
            # Find char offsets
            char_start = start  # Approximate: token index
            char_end = end
            neural_entities.append({
                "type": entity_type,
                "start": start,
                "end": end,
                "confidence": 0.90,
            })

        # Get rule entities
        rule_entities = rules.extract_entities(surface)
        
        # Combine: rule span can override neural span
        combined = list(neural_entities)
        for rule_entity in rule_entities:
            if rule_entity["type"] not in {"PER", "ORG", "LOC"}:
                continue
            start_char = rule_entity["start"]
            end_char = max(rule_entity["end"] - 1, rule_entity["start"])
            if start_char >= len(char_to_token):
                continue
            span_start = char_to_token[start_char]
            span_end = min(char_to_token[end_char] + 1, len(sentence.tokens))
            if span_start < 0 or span_end <= 0:
                continue
            
            # Check overlap
            overlapping_idx = None
            for i, ent in enumerate(combined):
                if not (span_end <= ent["start"] or span_start >= ent["end"]):
                    overlapping_idx = i
                    break
            
            if overlapping_idx is None:
                combined.append({
                    "type": rule_entity["type"],
                    "start": span_start,
                    "end": span_end,
                    "confidence": rule_entity.get("confidence", 0.95),
                })
                self.rule_hits[rule_entity["type"]] = self.rule_hits.get(rule_entity["type"], 0) + 1
            else:
                # Overlap → rule span can override if longer
                neural_ent = combined[overlapping_idx]
                neural_size = neural_ent["end"] - neural_ent["start"]
                rule_size = span_end - span_start
                
                if rule_size > neural_size:
                    combined[overlapping_idx] = {
                        "type": rule_entity["type"],
                        "start": span_start,
                        "end": span_end,
                        "confidence": rule_entity.get("confidence", 0.95),
                    }
                    self.rule_hits[rule_entity["type"]] = self.rule_hits.get(rule_entity["type"], 0) + 1

        # Convert back to tags
        return nc.entities_to_tags(
            [(e["type"], e["start"], e["end"]) for e in combined],
            len(sentence.tokens)
        )

    # -- text level (live demo) ----------------------------------------------------
    @torch.inference_mode()
    def predict_entities(self, text: str) -> list[dict[str, Any]]:
        """Character-offset entities for the interactive tester.

        Pipeline: PhoBERT -> char-aligned neural spans -> rule-layer refinement
        (``CustomHybridTagger`` only). Confidence per entity is the mean softmax
        probability of the words inside the span, not a hard-coded constant.
        """
        self._ensure_loaded()
        words = nc.segment_words(text)
        if not words:
            return []

        sentence = Sentence(tokens=words, tags=["O"] * len(words), source="live")
        tags, word_confidences = self._predict_batch([sentence])[0]
        if self.uses_rules:
            tags = self._apply_rules(sentence, tags)

        # Stage 1: neural entities, aligned back to char offsets in the raw text.
        neural_entities = nc.spans_to_char_entities(
            text,
            words,
            nc.tags_to_entities(tags),
            default_confidence=0.9,
            token_confidences=word_confidences,
            explanation="PhoBERT-base-v2 fine-tune dựa trên ngữ cảnh subword BPE.",
            source="PhoBERT Neural",
        )

        # Stage 2 & 3: rule layer may extend or replace a neural span.
        rules = self._ensure_rules()
        if rules is not None and hasattr(rules, "refine_neural_entities"):
            entities = rules.refine_neural_entities(neural_entities, text)
        elif rules is not None:
            # Fallback: only add rule spans that do not overlap a neural span.
            entities = list(neural_entities)
            for rule_entity in rules.extract_entities(text):
                if not any(
                    not (rule_entity["end"] <= item["start"] or rule_entity["start"] >= item["end"])
                    for item in entities
                ):
                    entities.append(rule_entity)
            entities.sort(key=lambda item: item["start"])
        else:
            entities = neural_entities

        for entity in entities:
            entity.setdefault("source", "PhoBERT Neural")
        return entities

    # -- metadata ------------------------------------------------------------------
    def _trainer_state_paths(self) -> list[str]:
        """Every ``checkpoint-*/trainer_state.json`` under the checkpoint directory."""
        if not os.path.isdir(self.checkpoint_dir):
            return []
        candidates = []
        for name in os.listdir(self.checkpoint_dir):
            if not name.startswith("checkpoint-"):
                continue
            path = os.path.join(self.checkpoint_dir, name, "trainer_state.json")
            if os.path.isfile(path):
                candidates.append(path)
        return sorted(candidates, key=lambda path: os.path.getmtime(path))

    def describe(self) -> dict[str, Any]:
        meta_path = os.path.join(self.checkpoint_dir, "training_args.bin")
        info = {
            "checkpoint": self.checkpoint_dir,
            "trained": self.is_trained,
            "labels": nc.LABELS,
            "maxLength": self.max_length,
        }
        # Read the newest checkpoint's trainer state instead of hardcoding a step
        # number that goes stale every time the model is fine-tuned again.
        for state_path in reversed(self._trainer_state_paths()):
            with open(state_path, "r", encoding="utf-8") as handle:
                state = json.load(handle)
            info["bestMetric"] = round(float(state.get("best_metric", 0.0)), 4)
            info["bestEpoch"] = state.get("best_model_checkpoint")
            info["globalStep"] = state.get("global_step")
            break
        if os.path.isfile(meta_path):
            info["trainingArgsPresent"] = True
        return info


class CustomHybridTagger(PhoBertTagger):
    """PhoBERT + the project's expert rule / gazetteer layer."""

    model_type = "custom_hybrid"
    display_name = "PhoBERT + Expert Rule Layer (Hybrid)"
    architecture = "Fine-tuned PhoBERT-base-v2 unioned with a gazetteer + disambiguation rules"
    uses_rules = True


def _repair_tags(labels: Sequence[str | None]) -> list[str]:
    """Force the argmax output into valid 7-label IOB2."""
    tags: list[str] = []
    previous = "O"
    for label in labels or []:
        tag = nc.normalize_iob2_tag(label or "O", previous)
        tags.append(tag)
        previous = tag
    return tags


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main() -> None:
    nc.enable_utf8_console()
    parser = argparse.ArgumentParser(description="Evaluate the PhoBERT checkpoint and its hybrid variant")
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--max-sentences", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save", action="store_true", help="write results/benchmark_phobert.json")
    args = parser.parse_args()

    test = nc.load_test_split()
    if args.max_sentences:
        test = test[: args.max_sentences]
    print(f">>> test split: {len(test):,} sentences")

    payload: dict[str, Any] = {}
    for model in (PhoBertTagger(args.checkpoint_dir), CustomHybridTagger(args.checkpoint_dir)):
        print(f"\n>>> loading {model.display_name} ...")
        started = time.perf_counter()
        predicted = model.predict_tags(test, batch_size=args.batch_size, progress=True)
        elapsed = time.perf_counter() - started
        extra = ("TIME", "ADDRESS") if model.uses_rules else ()
        metrics = nc.compute_metrics(test, predicted, extra_labels=extra)
        metrics["inferenceSeconds"] = round(elapsed, 2)
        metrics["msPerSentence"] = round(elapsed / max(1, len(test)) * 1000, 3)
        metrics["ruleHits"] = dict(model.rule_hits)
        nc.print_report(f"{model.display_name} - TEST (WikiANN test.conll)", metrics)
        model.metrics = metrics
        payload[model.model_type] = metrics

    if args.save:
        path = nc.write_json(os.path.join(nc.RESULTS_DIR, "benchmark_phobert.json"), payload)
        print(f">>> saved {path}")


if __name__ == "__main__":
    main()
