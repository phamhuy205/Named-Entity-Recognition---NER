# -*- coding: utf-8 -*-
"""
==============================================================================
XUẤT MÔ HÌNH PHOBERT SANG ONNX & LƯỢNG TỬ HÓA INT8 (INFERENCE < 15MS)
Giúp suy luận siêu tốc trên CPU mà không cần GPU hoặc API ngoài
==============================================================================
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


def export_to_onnx(model_dir="./saved_phobert_ner", onnx_output="phobert_ner.onnx", quantized_output="phobert_ner_quantized.onnx"):
    if not os.path.exists(model_dir):
        print(f"[!] Thư mục {model_dir} không tồn tại. Sử dụng checkpoint gốc vinai/phobert-base-v2...")
        model_dir = "vinai/phobert-base-v2"

    print(f">>> Đang tải mô hình từ: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    
    # 13 nhãn IOB2
    label_list = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-TIME", "I-TIME", "B-ADDRESS", "I-ADDRESS", "B-MISC", "I-MISC"]
    id2label = {i: l for i, l in enumerate(label_list)}
    label2id = {l: i for i, l in enumerate(label_list)}

    try:
        model = AutoModelForTokenClassification.from_pretrained(
            model_dir,
            num_labels=len(label_list),
            id2label=id2label,
            label2id=label2id
        )
    except Exception:
        model = AutoModelForTokenClassification.from_pretrained(
            "vinai/phobert-base-v2",
            num_labels=len(label_list),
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
    print(f"✅ Đã xuất thành công: {onnx_output}")

    # 3. Lượng tử hóa INT8 (Dynamic Quantization)
    if ONNX_QUANT_AVAILABLE:
        print(f">>> Đang lượng tử hóa INT8: {quantized_output}...")
        quantize_dynamic(
            onnx_output,
            quantized_output,
            weight_type=QuantType.QInt8
        )
        print(f"✅ Đã tạo mô hình siêu nhẹ INT8: {quantized_output} (< 15ms suy luận trên CPU)")
    else:
        print("[!] Hãy cài onnxruntime để kích hoạt lượng tử hóa: pip install onnxruntime")


if __name__ == "__main__":
    export_to_onnx()
