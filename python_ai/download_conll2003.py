# -*- coding: utf-8 -*-
"""Tải CoNLL-2003 (tiếng Anh) và xử lý đồng bộ với dữ liệu tiếng Việt.

Output:
    data/conll2003/train.json
    data/conll2003/valid.json
    data/conll2003/test.json

Định dạng JSON giống VLSP:
    [{"tokens": [...], "ner_tags": [...]}, ...]

Ánh xạ nhãn:
    CoNLL-2003: PER, ORG, LOC, MISC
    → IOB2 7 nhãn: O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC
    → MISC → O (bỏ qua, chỉ giữ 3 loại chính)
"""

import json
import os
from pathlib import Path

# === Cấu hình ===
OUTPUT_DIR = Path("data/conll2003")
DATASET_NAME = "eriktks/conll2003"

# Ánh xạ nhãn CoNLL-2003 → IOB2
# CoNLL-2003 dùng nhãn: PER, ORG, LOC, MISC
# Chuyển về IOB2 7 nhãn: O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC
LABEL_MAP = {
    "PER": "PER",
    "ORG": "ORG",
    "LOC": "LOC",
    "MISC": None,  # Bỏ qua MISC
}

# Nhãn số của CoNLL-2003 (theo dataset trên Hugging Face)
# 0=O, 1=B-PER, 2=I-PER, 3=B-ORG, 4=I-ORG, 5=B-LOC, 6=I-LOC, 7=B-MISC, 8=I-MISC
ID2LABEL = {
    0: "O",
    1: "B-PER",
    2: "I-PER",
    3: "B-ORG",
    4: "I-ORG",
    5: "B-LOC",
    6: "I-LOC",
    7: "B-MISC",
    8: "I-MISC",
}


def load_conll2003():
    """Tải CoNLL-2003 từ nguồn ổn định."""
    # Thử TensorFlow Datasets trước (nguồn ổn định)
    try:
        import tensorflow_datasets as tfds
        print("Thu: TensorFlow Datasets")
        dataset = tfds.load("conll2003", as_supervised=False)
        result = {}
        for split_name in ["train", "validation", "test"]:
            if split_name in dataset:
                result[split_name] = list(dataset[split_name])
                print(f"  {split_name}: {len(result[split_name])} cau")
        return result
    except Exception as e:
        print(f"  Loi: {e}")

    # Fallback: thử datasets với config khác
    try:
        from datasets import load_dataset
        print("Thu: datasets voi config khac")
        dataset = load_dataset("eriktks/conll2003", "default", trust_remote_code=True)
        print(f"  Train: {len(dataset['train'])} cau")
        return dataset
    except Exception as e:
        print(f"  Loi: {e}")

    # Fallback: tải từ GitHub
    print("\nFallback: Tai tu GitHub...")
    return load_from_github()


def load_from_github():
    """Tải CoNLL-2003 từ GitHub (định dạng CoNLL)."""
    import urllib.request

    # Nguồn tải CoNLL-2003 từ GitHub (thử nhiều nguồn)
    sources = [
        "https://raw.githubusercontent.com/dsindex/conll2003/master",
        "https://raw.githubusercontent.com/teropa/nlp/master/resources/corpora/conll2003",
        "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master",
    ]

    files = {
        "train": "train.txt",
        "valid": "valid.txt",
        "test": "test.txt",
    }

    dataset = {}
    for split_name, filename in files.items():
        print(f"  Tai {split_name}...")
        for base_url in sources:
            url = f"{base_url}/{filename}"
            try:
                with urllib.request.urlopen(url) as response:
                    content = response.read().decode("utf-8")
                dataset[split_name] = parse_conll_format(content)
                print(f"  {split_name}: {len(dataset[split_name])} cau")
                break
            except Exception as e:
                print(f"  Loi: {e}")
                continue
        else:
            print(f"  Khong tai duoc {split_name}")
            return None

    return dataset


def load_from_kaggle():
    """Tải CoNLL-2003 từ Kaggle dataset."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("  Cai dat: pip install kaggle")
        return None

    print("  Dang xac thuc Kaggle...")
    api = KaggleApi()
    api.authenticate()

    # Tải dataset từ Kaggle
    dataset_name = "alaakhaled/conll003-englishversion"
    output_path = "data/conll2003_kaggle"
    print(f"  Tai dataset: {dataset_name}")
    api.dataset_download_files(dataset_name, path=output_path, unzip=True)
    print(f"  Da tai ve: {output_path}")

    # Parse files
    dataset = {}
    for split_name in ["train", "valid", "test"]:
        filepath = f"{output_path}/{split_name}.txt"
        if os.path.exists(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
            dataset[split_name] = parse_conll_format(content)
            print(f"  {split_name}: {len(dataset[split_name])} cau")
        else:
            print(f"  Khong tim thay: {filepath}")
            return None

    return dataset


def parse_conll_format(content):
    """Parse định dạng CoNLL-2003 (4 cột: word POS chunk NER)."""
    sentences = []
    tokens = []
    tags = []

    for line in content.strip().split("\n"):
        if line.startswith("-DOCSTART-"):
            continue
        if line == "":
            if tokens:
                sentences.append({"tokens": tokens, "ner_tags": tags})
                tokens = []
                tags = []
            continue

        parts = line.split()
        if len(parts) >= 4:
            # CoNLL-2003: word POS chunk NER
            tokens.append(parts[0])
            tags.append(parts[-1])  # Cột cuối cùng là nhãn NER
        elif len(parts) >= 2:
            tokens.append(parts[0])
            tags.append(parts[-1])

    if tokens:
        sentences.append({"tokens": tokens, "ner_tags": tags})

    return sentences


def convert_to_iob2(tokens, ner_tags):
    """Chuyển nhãn CoNLL-2003 về IOB2 7 nhãn."""
    result_tokens = []
    result_tags = []

    for token, tag in zip(tokens, ner_tags):
        # Nhãn CoNLL-2003 đã ở định dạng IOB2: B-PER, I-PER, B-ORG, v.v.
        if tag in ("B-MISC", "I-MISC"):
            label = "O"
        elif tag in ("B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "O"):
            label = tag
        else:
            label = "O"

        # Sửa IOB2 không hợp lệ (I-X đứng sau O)
        if label.startswith("I-"):
            prev_tag = result_tags[-1] if result_tags else "O"
            prev_type = prev_tag.split("-")[-1] if "-" in prev_tag else "O"
            curr_type = label.split("-")[-1]
            if prev_type != curr_type:
                label = f"B-{curr_type}"

        result_tokens.append(token)
        result_tags.append(label)

    return result_tokens, result_tags


def process_split(dataset, split_name):
    """Xử lý một split (train/valid/test)."""
    data = dataset[split_name]
    processed = []

    for item in data:
        tokens = item["tokens"]
        ner_tags = item["ner_tags"]

        # Chuyển về IOB2
        tokens_iob2, tags_iob2 = convert_to_iob2(tokens, ner_tags)

        processed.append({
            "tokens": tokens_iob2,
            "ner_tags": tags_iob2,
            "source": "conll2003",
            "language": "en",
        })

    return processed


def save_json(data, filepath):
    """Lưu dữ liệu ra file JSON."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  Da luu: {filepath} ({len(data)} cau)")


def main():
    # Tạo thư mục output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Kiểm tra file local trước
    local_dir = Path("data/conll2003")
    if (local_dir / "train.txt").exists():
        print("Tim thay file local, doc truc tiep...")
        dataset = {}
        for split_name in ["train", "valid", "test"]:
            filepath = local_dir / f"{split_name}.txt"
            if filepath.exists():
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                dataset[split_name] = parse_conll_format(content)
                print(f"  {split_name}: {len(dataset[split_name])} cau")
            else:
                print(f"  Khong tim thay: {filepath}")
                return
    else:
        # Tải dataset từ internet
        dataset = load_conll2003()
        if dataset is None:
            return

    # Xử lý từng split
    print("\nXu ly du lieu...")
    train_data = process_split(dataset, "train")
    valid_data = process_split(dataset, "valid")
    test_data = process_split(dataset, "test")

    # Lưu
    print("\nLuu du lieu...")
    save_json(train_data, OUTPUT_DIR / "train.json")
    save_json(valid_data, OUTPUT_DIR / "valid.json")
    save_json(test_data, OUTPUT_DIR / "test.json")

    # Thống kê
    print("\nThong ke nhan:")
    for name, data in [("Train", train_data), ("Valid", valid_data), ("Test", test_data)]:
        labels = {}
        for item in data:
            for tag in item["ner_tags"]:
                labels[tag] = labels.get(tag, 0) + 1
        print(f"  {name}: {labels}")

    print(f"\nHoan thanh! Du lieu luu tai: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
