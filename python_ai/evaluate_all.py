# -*- coding: utf-8 -*-
"""Score all four NER models on the same held-out data and emit one benchmark file.

This is the single source of truth for every F1 number shown in the web UI. Nothing
here is hand-written: run the script, read ``results/benchmark.json``.

    python evaluate_all.py                       # WikiANN test (10,000 sentences)
    python evaluate_all.py --test-set both       # + VLSP news-domain holdout
    python evaluate_all.py --test-set wikiann --max-sentences 500   # quick run
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from typing import Any, Sequence

import ner_common as nc
import model_registry as registry
from ner_common import Sentence

BENCHMARK_PATH = os.path.join(nc.RESULTS_DIR, "benchmark.json")

# Mô tả tập huấn luyện được TÍNH TỪ DỮ LIỆU THẬT lúc chạy (xem
# ``nc.describe_train_split``) thay vì hard-code: số câu trong mô tả cũ (33,486) đã
# sai lệch với dữ liệu đang có trên đĩa (VLSP bị xoá khỏi data/vlsp).
TRAIN_SPLIT_DESCRIPTION = nc.describe_train_split()

MODEL_NOTES = {
    "crf": {
        "family": "thống kê ( discriminative )",
        "trainCommand": "python crf_model.py train",
        "strengthsNote": "Suy luận nhanh nhất, không cần GPU, giải thích được từng đặc trưng.",
        "weaknessesNote": "Chỉ nhìn được cửa sổ ngữ cảnh cố định, dễ bỏ sót thực thể dài nhiều âm tiết.",
    },
    "bilstm_crf": {
        "family": "hồi quy ngẫu nhiên (neural)",
        "trainCommand": "python bilstm_model.py train",
        "strengthsNote": "Học được biểu diễn từ và chuỗi nhãn, không cần trích xuất đặc trưng thủ công.",
        "weaknessesNote": "Từ hiếm (OOV) nằm ngoài từ điển embedding, và embedding huấn luyện từ đầu.",
    },
    "phobert": {
        "family": "Transformer tiền huấn luyện",
        "trainCommand": "python train_phobert.py 3",
        "strengthsNote": "BPE subword xử lý tốt từ ghép tiếng Việt và ngữ cảnh dài.",
        "weaknessesNote": "Nặng (~135M tham số), suy luận chậm hơn CRF, phụ thuộc miền dữ liệu huấn luyện.",
    },
    "custom_hybrid": {
        "family": "lai (neural + luật)",
        "trainCommand": "python train_phobert.py 3  # cùng checkpoint, cộng tầng luật",
        "strengthsNote": "Tầng luật bắt được thực thể mà mô hình bỏ sót trong miền tin tức - chính trị.",
        "weaknessesNote": "Phải bảo trì từ điển và quy tắc; không cải thiện được ngoài phạm vi gazetteer.",
    },
}


def _load_test_set(name: str) -> list[Sentence]:
    """Load a test split, refusing to return an empty set.

    An empty set would otherwise be scored as F1 = 0.00 and end up in the UI looking
    like a real measurement of a broken model.
    """
    if name == "wikiann":
        sentences = nc.load_test_split()
        if not sentences:
            raise FileNotFoundError(
                f"Không đọc được WikiANN test tại {os.path.join(nc.DATA_DIR, 'wikiann_vi', 'test.conll')}"
            )
        return sentences
    if name == "vlsp":
        return nc.load_vlsp_holdout()  # đã raise FileNotFoundError khi thiếu dữ liệu
    raise ValueError(f"Unknown test set: {name}")


def _newest_trainer_state() -> str:
    """Newest ``checkpoint-*/trainer_state.json`` written by the PhoBERT trainer.

    ``Trainer`` saves the state inside each checkpoint directory, and the directory
    name carries the global step, so the path changes every re-run. The previous
    hard-coded ``checkpoint-12558`` pointed at a directory that no longer exists.
    """
    directory = registry._checkpoint_dir()
    candidates = []
    if os.path.isdir(directory):
        for name in os.listdir(directory):
            if not name.startswith("checkpoint-"):
                continue
            path = os.path.join(directory, name, "trainer_state.json")
            if os.path.isfile(path):
                candidates.append(path)
    if not candidates:
        return os.path.join(directory, "trainer_state.json")
    return max(candidates, key=os.path.getmtime)


def _training_metadata(model_type: str) -> dict[str, Any]:
    """Read whatever the training script recorded next to the weights."""
    if model_type == "crf":
        path = os.path.join(nc.MODELS_DIR, "crf", "metadata.json")
    elif model_type == "bilstm_crf":
        path = os.path.join(nc.MODELS_DIR, "bilstm_crf", "metadata.json")
    else:
        path = _newest_trainer_state()

    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    if model_type == "crf":
        return {
            "library": "sklearn-crfsuite",
            "hyperparameters": data.get("hyperparameters", {}),
            "trainingSeconds": data.get("trainingSeconds"),
            "validation": (data.get("metrics") or {}).get("precision") is not None,
        }
    if model_type == "bilstm_crf":
        return {
            "library": "torch",
            "parameters": data.get("parameters"),
            "hyperparameters": data.get("hyperparameters", {}),
            "trainingSeconds": data.get("trainingSeconds"),
            "history": data.get("history", []),
        }
    history = [
        {k: v for k, v in entry.items() if k in {"epoch", "eval_f1", "eval_loss", "train_loss"}}
        for entry in data.get("log_history", [])
        if "eval_f1" in entry
    ]
    return {
        "library": "transformers",
        "baseModel": "vinai/phobert-base-v2",
        "bestMetric": data.get("best_metric"),
        "bestCheckpoint": data.get("best_model_checkpoint"),
        "epochs": data.get("epoch"),
        "history": history,
    }


def _evaluate(model_type: str, test: Sequence[Sentence], batch_size: int) -> dict[str, Any]:
    model = registry.get_model(model_type)
    if model is None:
        raise RuntimeError(f"Model '{model_type}' chưa được train. Không thể chấm điểm.")

    kwargs = {"batch_size": batch_size, "progress": True} if model_type in {"phobert", "custom_hybrid"} else {}
    started = time.perf_counter()
    predicted = registry.predict_tags(model_type, test, **kwargs)
    elapsed = time.perf_counter() - started

    extra = ("TIME",) if model_type == "custom_hybrid" else ()
    metrics = nc.compute_metrics(test, predicted, extra_labels=extra)
    metrics["inferenceSeconds"] = round(elapsed, 2)
    metrics["msPerSentence"] = round(elapsed / max(1, len(test)) * 1000, 3)
    if hasattr(model, "rule_hits"):
        metrics["ruleHits"] = dict(model.rule_hits)
    return metrics


def _warmup_latency(model_type: str, sentences: Sequence[str]) -> float:
    """Mean single-sentence latency in ms, measured on this machine."""
    model = registry.get_model(model_type)
    if model is None:
        return 0.0
    timings: list[float] = []
    for text in sentences:
        started = time.perf_counter()
        try:
            registry.predict_entities(model_type, text)
        except Exception:
            continue
        timings.append((time.perf_counter() - started) * 1000)
    return round(sum(timings) / len(timings), 2) if timings else 0.0


def main() -> None:
    nc.enable_utf8_console()
    nc.set_seed()

    parser = argparse.ArgumentParser(description="Evaluate all four Vietnamese NER models")
    parser.add_argument("--test-set", default="wikiann", choices=["wikiann", "vlsp", "both"])
    parser.add_argument("--max-sentences", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--only", default="", help="comma separated model types")
    parser.add_argument("--output", default=BENCHMARK_PATH)
    args = parser.parse_args()

    names = ["wikiann", "vlsp"] if args.test_set == "both" else [args.test_set]
    wanted = [item.strip() for item in args.only.split(",") if item.strip()] or registry.MODEL_ORDER
    wanted = [item for item in wanted if item in registry.MODEL_LABELS]

    latency_samples = [
        "Chiều 18/8, Thủ tướng Chính phủ Lê Minh Hưng chủ trì Phiên họp Chính phủ tháng 8/2026.",
        "Bộ Chính trị họp tại Hà Nội để triển khai nghị quyết về phát triển kinh tế tư nhân.",
        "Ông Nguyễn Văn A và bà Trần Thị B dự hội nghị ở thành phố Hồ Chí Minh.",
    ]

    payload: dict[str, Any] = {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": _torch_version(),
            "device": "cuda" if _cuda() else "cpu",
        },
        "protocol": {
            "labelSchema": nc.LABELS,
            "metric": "seqeval strict entity-level micro P/R/F1, restricted to PER/ORG/LOC",
            "trainSplit": TRAIN_SPLIT_DESCRIPTION,
            "seed": nc.DEFAULT_SEED,
            "note": (
                "Mọi mô hình dùng chung một tập huấn luyện, một lược đồ nhãn 7 lớp và "
                "một bộ chấm điểm. Số liệu TIME/ADDRESS của tầng luật không nằm trong "
                "nhãn chuẩn nên không tính vào F1 so sánh."
            ),
        },
        "testSets": {name: nc.TEST_SETS[name] for name in names},
        "models": {},
    }

    for name in names:
        try:
            test = _load_test_set(name)
        except FileNotFoundError as error:
            # Thiếu dữ liệu tập test → bỏ qua tập đó thay vì chấm 0 câu rồi báo F1 = 0.00.
            print(f"\n[!] Bỏ qua test set '{name}': {error}")
            payload.setdefault("skippedTestSets", {})[name] = str(error)
            continue
        if args.max_sentences:
            test = test[: args.max_sentences]
        print("=" * 72)
        print(f"TEST SET '{name}': {len(test):,} sentences, {sum(len(s) for s in test):,} tokens")
        print(nc.TEST_SETS[name])
        print("=" * 72)

        for model_type in wanted:
            if not registry.is_trained(model_type):
                print(f"\n### {registry.MODEL_LABELS[model_type]}: CHƯA TRAIN - bỏ qua")
                continue
            print(f"\n### {registry.MODEL_LABELS[model_type]}")
            try:
                metrics = _evaluate(model_type, test, args.batch_size)
            except Exception as error:
                print(f"    [LỖI] {error}")
                continue

            nc.print_report(f"{registry.MODEL_LABELS[model_type]} / {name}", metrics)
            if not args.skip_latency:
                metrics["latencyMsPerSentence"] = _warmup_latency(model_type, latency_samples)
                print(f"    latency 1 câu (TB {len(latency_samples)} mẫu) = "
                      f"{metrics['latencyMsPerSentence']} ms")

            entry = payload["models"].setdefault(model_type, {})
            entry.update(
                {
                    "modelType": model_type,
                    "label": registry.MODEL_LABELS[model_type],
                    "trained": True,
                    "testSet": name,
                    "testSetDescription": nc.TEST_SETS[name],
                    "metrics": metrics,
                    "training": _training_metadata(model_type),
                    **MODEL_NOTES.get(model_type, {}),
                }
            )

    if not payload["models"]:
        print("\n[!] Không model nào đã train. Chạy trước:")
        print("    python crf_model.py train")
        print("    python bilstm_model.py train")
        print("    python train_phobert.py 3")
        return

    ordered = [m for m in registry.MODEL_ORDER if m in payload["models"]]
    payload["leaderboard"] = sorted(
        ordered, key=lambda key: payload["models"][key]["metrics"]["f1"], reverse=True
    )
    payload["summaryTable"] = [
        {
            "modelType": key,
            "label": registry.MODEL_LABELS[key],
            "testSet": payload["models"][key]["testSet"],
            "precision": payload["models"][key]["metrics"]["precision"],
            "recall": payload["models"][key]["metrics"]["recall"],
            "f1": payload["models"][key]["metrics"]["f1"],
        }
        for key in payload["models"]
    ]

    path = nc.write_json(args.output, payload)
    print("\n" + "=" * 72)
    print("BẢNG TỔNG HỢP")
    print("=" * 72)
    print(f"{'model':<44}{'test':<10}{'P':>8}{'R':>8}{'F1':>8}")
    for row in payload["summaryTable"]:
        print(f"{row['label'][:43]:<44}{row['testSet']:<10}"
              f"{row['precision']:>8.2f}{row['recall']:>8.2f}{row['f1']:>8.2f}")
    print(f"\n>>> Đã ghi {path}")


def _torch_version() -> str:
    try:
        import torch

        return torch.__version__
    except Exception:
        return "unavailable"


def _cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


if __name__ == "__main__":
    main()
