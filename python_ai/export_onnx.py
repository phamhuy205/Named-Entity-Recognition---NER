# -*- coding: utf-8 -*-
"""
Xuất checkpoint PhoBERT sang ONNX và (tuỳ chọn) lượng tử hoá INT8.

Mặc định đọc checkpoint ``saved_custom_hybrid_ner`` và ghi file ``.onnx`` ngay bên
trong thư mục đó, vì ``phobert_model.PhoBertTagger._load_onnx_session`` tự dò đúng
vị trí này. Nếu không có file ONNX thì lõi vẫn chạy PyTorch bình thường.

    python export_onnx.py                      # full-precision ONNX + INT8
    python export_onnx.py --model-dir X --no-quantize

Lưu ý về latency: số "< 15ms" từng được ghi trong tài liệu là ƯỚC LƯỢNG, không phải
số đo trên máy này. Chạy ``python evaluate_all.py`` để lấy số latency thật.
"""

import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
try:
    from onnxruntime.quantization import quantize_dynamic, QuantType
    ONNX_QUANT_AVAILABLE = True
except ImportError:
    ONNX_QUANT_AVAILABLE = False

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_custom_hybrid_ner")
LABEL_LIST = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


def export_to_onnx(model_dir=DEFAULT_MODEL_DIR, onnx_output=None, quantized_output=None, quantize=True):
    if not os.path.exists(model_dir):
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint đã train: {model_dir}. "
            "Hãy truyền --model-dir tới thư mục chứa config.json + model.safetensors."
        )

    if onnx_output is None:
        onnx_output = os.path.join(model_dir, "phobert_ner.onnx")
    if quantized_output is None:
        quantized_output = os.path.join(model_dir, "phobert_ner_quantized.onnx")

    print(f">>> Đang tải mô hình từ: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)

    id2label = {i: label for i, label in enumerate(LABEL_LIST)}
    label2id = {label: i for i, label in enumerate(LABEL_LIST)}

    try:
        model = AutoModelForTokenClassification.from_pretrained(
            model_dir,
            num_labels=len(LABEL_LIST),
            id2label=id2label,
            label2id=label2id
        )
    except Exception:
        model = AutoModelForTokenClassification.from_pretrained(
            "vinai/phobert-base-v2",
            num_labels=len(LABEL_LIST),
            id2label=id2label,
            label2id=label2id
        )

    model.eval()

    # 1. Tạo Dummy Input
    dummy_text = "Thủ tướng Phạm Minh Chính thăm Đà Nẵng"
    inputs = tokenizer(dummy_text, return_tensors="pt")

    # 2. Xuất sang ONNX
    print(f">>> Đang xuất mô hình PyTorch sang ONNX: {onnx_output}...")
    torch.onnx.export(
        model,
        (inputs["input_ids"], inputs["attention_mask"]),
        onnx_output,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size", 1: "seq_len"}
        },
        opset_version=14
    )
    print(f"OK: đã xuất {onnx_output}")

    # 3. Lượng tử hóa INT8 (Dynamic Quantization)
    if quantize and ONNX_QUANT_AVAILABLE:
        print(f">>> Đang lượng tử hóa INT8: {quantized_output}...")
        quantize_dynamic(
            onnx_output,
            quantized_output,
            weight_type=QuantType.QInt8
        )
        print(f"OK: đã tạo {quantized_output} (đây là file lõi sẽ tự nạp khi có)")
    elif quantize:
        print("[!] Hãy cài onnxruntime để kích hoạt lượng tử hóa: pip install onnxruntime")

    print(">>> Kiểm chứng: python evaluate_all.py --only phobert --skip-latency")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export checkpoint PhoBERT NER sang ONNX")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--onnx-output", default=None)
    parser.add_argument("--quantized-output", default=None)
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args()
    export_to_onnx(args.model_dir, args.onnx_output, args.quantized_output,
                   quantize=not args.no_quantize)
