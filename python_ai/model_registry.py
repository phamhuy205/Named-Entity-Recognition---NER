# -*- coding: utf-8 -*-
"""Single entry point that exposes the Hybrid NER model.

    custom_hybrid  PhoBERT + tầng luật chuyên gia

Đây là mô hình duy nhất được phục vụ. Các mô hình đối chuẩn (CRF, Bi-LSTM-CRF,
PhoBERT thuần) vẫn còn file riêng trong ``python_ai/`` và chạy độc lập qua script
của chúng, nhưng không nằm trong registry nên web UI và API không chọn được.

The model speaks the same two interfaces:

``predict_tags(sentences) -> list[list[str]]``   word-level IOB2 (used for scoring)
``predict_entities(text) -> list[dict]``          char-offset spans (used by the web UI)

Models load lazily and are cached, so a missing checkpoint degrades to "not trained"
instead of crashing the service.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Sequence

import ner_common as nc
from ner_common import Sentence

MODEL_ORDER = ["custom_hybrid"]
MODEL_LABELS = {
    "custom_hybrid": "PhoBERT + Expert Rule Layer (Hybrid)",
}

_cache: dict[str, Any] = {}
_lock = threading.Lock()


def _checkpoint_dir() -> str:
    return os.environ.get("CUSTOM_MODEL_DIR") or os.path.join(nc.BASE_DIR, "saved_custom_hybrid_ner")


def _build(model_type: str):
    if model_type == "custom_hybrid":
        from phobert_model import CustomHybridTagger

        return CustomHybridTagger(_checkpoint_dir())

    raise ValueError(f"Unknown model type: {model_type}")


def get_model(model_type: str):
    """Return a loaded model instance, or ``None`` when it has not been trained."""
    if model_type not in MODEL_LABELS:
        return None
    with _lock:
        if model_type in _cache:
            return _cache[model_type]
    try:
        model = _build(model_type)
    except Exception as error:  # missing checkpoint / missing dependency
        print(f"[WARN] Không nạp được model '{model_type}': {error}")
        with _lock:
            _cache[model_type] = None
        return None
    with _lock:
        _cache[model_type] = model
    return model


def is_trained(model_type: str) -> bool:
    """Cheap disk-level check that does not load the model into memory."""
    try:
        if model_type in MODEL_LABELS:
            directory = _checkpoint_dir()
            return os.path.isfile(os.path.join(directory, "config.json")) and os.path.isfile(
                os.path.join(directory, "model.safetensors")
            )
    except Exception:
        return False
    return False


def status(load_models: bool = True) -> list[dict[str, Any]]:
    """Per-model readiness + metadata, consumed by ``GET /models``."""
    report: list[dict[str, Any]] = []
    for model_type in MODEL_ORDER:
        entry: dict[str, Any] = {
            "modelType": model_type,
            "label": MODEL_LABELS[model_type],
            "trained": is_trained(model_type),
            "loaded": False,
        }
        if entry["trained"]:
            model = get_model(model_type) if load_models else _cache.get(model_type)
            entry["loaded"] = model is not None
            if model is not None:
                entry["description"] = getattr(model, "architecture", "")
                entry["usesRules"] = bool(getattr(model, "uses_rules", False))
                if hasattr(model, "parameter_count"):
                    entry["parameters"] = model.parameter_count()
                if hasattr(model, "describe"):
                    entry.update({k: v for k, v in model.describe().items() if k != "labels"})
        report.append(entry)
    return report


def predict_tags(model_type: str, sentences: Sequence[Sentence], **kwargs) -> list[list[str]]:
    model = get_model(model_type)
    if model is None:
        raise RuntimeError(f"Model '{model_type}' chưa được train hoặc không nạp được.")
    return model.predict_tags(sentences, **kwargs)


def predict_entities(model_type: str, text: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Char-offset entities for the web UI, plus latency information.

    Raises ``RuntimeError`` when the model is unavailable so the caller can decide
    whether to fall back or report the failure instead of inventing a prediction.
    """
    model = get_model(model_type)
    if model is None:
        raise RuntimeError(f"Model '{model_type}' chưa được train hoặc không nạp được.")

    started = time.perf_counter()
    entities = model.predict_entities(text)
    tokens_count = len(text.split())
    latency = (time.perf_counter() - started) * 1000
    return entities, {"latencyMs": round(latency, 2), "tokensCount": tokens_count}
