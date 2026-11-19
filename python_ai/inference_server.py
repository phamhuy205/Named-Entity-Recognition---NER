# -*- coding: utf-8 -*-
"""
=============================================================================
LOCAL VIETNAMESE NER MICROSERVICE (FASTAPI / PYTHON AI CORE)
=============================================================================
Phục vụ mô hình Hybrid NER tiếng Việt:

    custom_hybrid   PhoBERT + tầng luật chuyên gia

Mô hình nào chưa train sẽ trả về 503 kèm lý do thay vì bịa kết quả.
Số liệu F1 không nằm ở đây: đọc từ GET /benchmark -> python_ai/results/benchmark.json.
=============================================================================
"""

import json
import os
import time
from typing import List, Optional

import model_registry as registry
import ner_common as nc
from ner_common import Sentence
from pydantic import BaseModel

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    import uvicorn

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

try:
    import onnxruntime as ort  # noqa: F401

    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

from vietnamese_segmenter import segment_vietnamese_text

BENCHMARK_PATH = os.path.join(nc.RESULTS_DIR, "benchmark.json")

app = FastAPI(
    title="Vietnamese NER AI Engine",
    description="Microservice phục vụ mô hình Hybrid NER tiếng Việt: PhoBERT + Tầng Luật",
    version="4.0.0",
)

if FASTAPI_AVAILABLE:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

LABEL_LIST = nc.LABELS
ENTITY_DESCRIPTIONS = {
    "custom_hybrid": "PhoBERT fine-tune kết hợp tầng tri thức chuyên gia (gazetteer + quy tắc)",
}
ENGINE_NAMES = {
    "custom_hybrid": "Python FastAPI + PhoBERT checkpoint + Expert Rule Layer",
}


class PredictRequest(BaseModel):
    text: str
    modelType: Optional[str] = "custom_hybrid"


class EntityItem(BaseModel):
    id: Optional[str] = None
    text: str
    type: str
    start: int
    end: int
    confidence: float
    explanation: Optional[str] = None


class TokenItem(BaseModel):
    index: int
    word: str
    posTag: str
    iobTag: str
    entityType: str
    confidence: float


class PredictResponse(BaseModel):
    text: str
    modelType: str
    entities: List[EntityItem]
    tokens: List[TokenItem]
    latencyMs: float
    tokensCount: int
    modelDescription: str
    engine: str
    isPythonCoreConnected: bool = True


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------


def _normalise_model_type(model_type: Optional[str]) -> str:
    """Accept the legacy aliases the front-end and docs used to send."""
    value = (model_type or "custom_hybrid").strip()
    aliases = {
        "hybrid": "custom_hybrid",
        "custom": "custom_hybrid",
        "rule": "custom_hybrid",
        "phobert": "custom_hybrid",
    }
    value = aliases.get(value.lower(), value)
    if value not in registry.MODEL_LABELS:
        raise HTTPException(
            status_code=400,
            detail=f"modelType '{model_type}' không hợp lệ. Chấp nhận: {', '.join(registry.MODEL_LABELS)}",
        )
    return value


def _build_tokens(text: str, entities: List[dict]) -> List[dict]:
    """Whitespace tokens annotated with IOB2 tags from the entity char offsets."""
    tokens: List[dict] = []
    cursor = 0
    for index, word in enumerate(text.split()):
        start = text.find(word, cursor)
        if start < 0:
            start = cursor
        cursor = start + len(word)
        match = next((e for e in entities if e["start"] <= start < e["end"]), None)
        tokens.append(
            {
                "index": index,
                "word": word,
                "posTag": "Np" if word[:1].isupper() else "N",
                "iobTag": f"{'B' if start == match['start'] else 'I'}-{match['type']}" if match else "O",
                "entityType": match["type"] if match else "O",
                "confidence": round(float(match.get("confidence", 0.9)), 4) if match else 0.99,
            }
        )
    return tokens


def _with_ids(entities: List[dict], prefix: str) -> List[dict]:
    return [
        {"id": f"{prefix}-{index}", **entity, "confidence": round(float(entity.get("confidence", 0.9)), 4)}
        for index, entity in enumerate(entities)
    ]


# ------------------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------------------


@app.get("/health")
def health_check():
    return {
        "status": "online",
        "engine": "Python NER Core (Hybrid)",
        "models": {
            model_type: registry.is_trained(model_type)
            for model_type in registry.MODEL_ORDER
        },
        "labels": LABEL_LIST,
        "onnxAvailable": ONNX_AVAILABLE,
        "timestamp": time.time(),
    }


@app.get("/models")
def list_models():
    """Which models are trained, and where their weights live."""
    return {"models": registry.status(load_models=False), "labels": LABEL_LIST}


@app.get("/benchmark")
def get_benchmark():
    """Serve the measured numbers produced by ``evaluate_all.py``.

    There is deliberately no hard-coded fallback: if the file is missing the UI is
    told the benchmark has not been run yet.
    """
    if not os.path.isfile(BENCHMARK_PATH):
        raise HTTPException(
            status_code=503,
            detail=(
                "Chưa có kết quả đánh giá. Chạy: python evaluate_all.py --test-set both "
                f"(kỳ vọng file {BENCHMARK_PATH})"
            ),
        )
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


@app.post("/predict", response_model=PredictResponse)
def predict_ner(req: PredictRequest):
    started = time.perf_counter()
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Văn bản không được để trống")

    model_type = _normalise_model_type(req.modelType)
    if not registry.is_trained(model_type):
        raise HTTPException(
            status_code=503,
            detail=(
                f"Mô hình '{model_type}' chưa được huấn luyện. "
                f"Chạy lệnh trong README: {MODEL_TRAIN_HINT.get(model_type, '')}"
            ),
        )

    try:
        entities, info = registry.predict_entities(model_type, text)
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "text": text,
        "modelType": model_type,
        "entities": _with_ids(entities, f"{model_type}-ent"),
        "tokens": _build_tokens(text, entities),
        "latencyMs": info["latencyMs"],
        "tokensCount": info["tokensCount"],
        "modelDescription": ENTITY_DESCRIPTIONS.get(model_type, model_type),
        "engine": ENGINE_NAMES.get(model_type, "Python FastAPI"),
        "isPythonCoreConnected": True,
    }


@app.post("/predict-tags")
def predict_tags_endpoint(text: str = "", modelType: str = "custom_hybrid"):
    """Word-level IOB2 tags after PyVi segmentation. Used for debugging/training UI."""
    model_type = _normalise_model_type(modelType)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Văn bản không được để trống")
    words = [word for word in segment_vietnamese_text(text).split() if word]
    sentence = Sentence(tokens=words, tags=["O"] * len(words), source="live")
    try:
        tags = registry.predict_tags(model_type, [sentence])[0]
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {
        "modelType": model_type,
        "tokens": words,
        "tags": tags,
        "entities": [
            {"type": entity_type, "start": start, "end": end, "text": " ".join(words[start:end])}
            for entity_type, start, end in nc.tags_to_entities(tags)
        ],
    }


MODEL_TRAIN_HINT = {
    "custom_hybrid": "python train_phobert.py 3",
}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"KHOI DONG PYTHON NER CORE TAI http://127.0.0.1:{port}")
    for entry in registry.status(load_models=False):
        state = "san sang" if entry["trained"] else "CHUA TRAIN"
        print(f"  - {entry['label']:<45} {state}")
    if FASTAPI_AVAILABLE:
        uvicorn.run(app, host="127.0.0.1", port=port)
    else:
        print("[!] Cai dat: pip install fastapi uvicorn")
