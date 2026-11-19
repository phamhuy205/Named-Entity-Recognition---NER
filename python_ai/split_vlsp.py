# -*- coding: utf-8 -*-
"""Chia tập dữ liệu VLSP 2016 thành train/test."""

import json
import random
from pathlib import Path

# === Cấu hình ===
INPUT_FILE = "data/vlsp/train.json"
OUTPUT_DIR = "data/vlsp_split"
TEST_SIZE = 0.2  # 20% test
RANDOM_SEED = 42

# === Đọc dữ liệu ===
print(f"Reading data from: {INPUT_FILE}")
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total sentences: {len(data)}")

# === Chia dữ liệu ===
random.seed(RANDOM_SEED)
random.shuffle(data)

split_idx = int(len(data) * (1 - TEST_SIZE))
train_data = data[:split_idx]
test_data = data[split_idx:]

print(f"Train: {len(train_data)} sentences ({len(train_data)/len(data)*100:.1f}%)")
print(f"Test: {len(test_data)} sentences ({len(test_data)/len(data)*100:.1f}%)")

# === Lưu kết quả ===
output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)

train_file = output_dir / "train.json"
test_file = output_dir / "test.json"

with open(train_file, "w", encoding="utf-8") as f:
    json.dump(train_data, f, ensure_ascii=False, indent=2)

with open(test_file, "w", encoding="utf-8") as f:
    json.dump(test_data, f, ensure_ascii=False, indent=2)

print(f"\nSaved:")
print(f"  Train: {train_file}")
print(f"  Test: {test_file}")

# === Thống kê nhãn ===
def count_labels(dataset):
    labels = {}
    for item in dataset:
        for tag in item.get("ner_tags", []):
            labels[tag] = labels.get(tag, 0) + 1
    return labels

print(f"\nLabel statistics:")
print(f"  Train: {count_labels(train_data)}")
print(f"  Test: {count_labels(test_data)}")
