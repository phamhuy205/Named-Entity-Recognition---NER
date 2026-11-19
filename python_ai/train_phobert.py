# -*- coding: utf-8 -*-
"""
==============================================================================
HUẤN LUYỆN MÔ HÌNH PHOBERT FOR VIETNAMESE NAMED ENTITY RECOGNITION (NER)
Kiến trúc: PhoBERT-base-v2 (12-layer Transformer - 135M Parameters)
Framework: PyTorch + Hugging Face Transformers + Seqeval
==============================================================================
"""

import os
import sys
import json
import torch
import numpy as np
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)
from seqeval.metrics import classification_report, f1_score
from vietnamese_segmenter import segment_vietnamese_text

import ner_common as nc

# 1. Định nghĩa tập nhãn chuẩn IOB2: chỉ giữ PER, LOC, ORG và O
LABEL_LIST = [
    "O",
    "B-PER", "I-PER",
    "B-ORG", "I-ORG",
    "B-LOC", "I-LOC"
]
label2id = {label: i for i, label in enumerate(LABEL_LIST)}
id2label = {i: label for i, label in enumerate(LABEL_LIST)}

MODEL_NAME = "vinai/phobert-base-v2"

# Một nguồn duy nhất cho ánh xạ id của VLSP. Script từng giữ một bản sao riêng
# của dict này; dùng chung nc.VLSP_ID_TO_TAG để nhãn gold lúc train không bao
# giờ có thể lệch với nhãn gold lúc chấm điểm nữa.
VLSP_ID_TO_TAG = nc.VLSP_ID_TO_TAG


def normalize_iob2_tag(tag: str, previous_tag: str = "O") -> str:
    """Keep only PER/LOC/ORG and repair invalid IOB2 continuations."""
    if tag == "O" or tag.split("-", 1)[-1] not in {"PER", "LOC", "ORG"}:
        return "O"

    prefix, entity_type = tag.split("-", 1)
    if prefix not in {"B", "I"}:
        return "O"
    if prefix == "I" and previous_tag not in {f"I-{entity_type}", f"B-{entity_type}"}:
        return f"B-{entity_type}"
    return f"{prefix}-{entity_type}"



def load_dataset_from_conll(file_path: str):
    """
    Hàm đọc tập dữ liệu chuẩn CoNLL / VLSP dạng:
    Word \t Tag (ví dụ: Thủ_tướng \t O, Phạm_Minh_Chính \t B-PER)
    """
    sentences = []
    current_tokens = []
    current_labels = []

    if not os.path.exists(file_path):
        print(f"[!] Không tìm thấy file {file_path}, tạo bộ dữ liệu mẫu...")
        return None

    previous_tag = "O"
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if current_tokens:
                    sentences.append({"tokens": current_tokens, "ner_tags": current_labels})
                    current_tokens = []
                    current_labels = []
                previous_tag = "O"
            else:
                parts = line.split()
                if len(parts) >= 2:
                    word = parts[0]
                    tag = normalize_iob2_tag(parts[-1], previous_tag)
                    current_tokens.append(word)
                    current_labels.append(label2id[tag])
                    previous_tag = tag

    if current_tokens:
        sentences.append({"tokens": current_tokens, "ner_tags": current_labels})

    return sentences


def load_dataset_from_vlsp(file_path: str):
    """Read VLSP/CoNLL JSON and map tags to the shared 7-label IOB2 schema."""
    if not os.path.exists(file_path):
        return None

    with open(file_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    sentences = []
    for record in records:
        tokens = record.get("tokens", [])
        tag_ids = record.get("ner_tags", [])
        if len(tokens) != len(tag_ids) or not tokens:
            continue

        labels = []
        previous_tag = "O"
        for tag_id in tag_ids:
            # Hỗ trợ cả nhãn số (VLSP) và nhãn chuỗi (CoNLL-2003)
            if isinstance(tag_id, int):
                raw_tag = VLSP_ID_TO_TAG.get(tag_id, "O")
            else:
                raw_tag = str(tag_id)
            tag = normalize_iob2_tag(raw_tag, previous_tag)
            labels.append(label2id[tag])
            previous_tag = tag
        sentences.append({"tokens": tokens, "ner_tags": labels})

    return sentences


def create_sample_training_data():
    """
    Dữ liệu huấn luyện mẫu tiếng Việt (đã qua tiền xử lý tách từ ghép)
    Bao gồm các mẫu đối sánh phân biệt đa nghĩa chuyên sâu:
    - Tên người (PER) vs. Tên Quốc gia (LOC) như: Anh, Đức, Pháp, Nga, Mỹ, Ý, Úc, Lào
    - Danh từ riêng họ tên vs. Từ xưng hô / Quan hệ ngoại giao
    """
    data = [
        # --- NHÓM 1: CÁC MẪU ĐỐI SÁNH ĐA NGHĨA TÊN NGƯỜI (PER) vs TÊN QUỐC GIA (LOC) ---
        {
            # "Hà Anh Đức đi du học tại nước Đức và thăm người thân ở Anh."
            "tokens": ["Ông", "Hà_Anh_Đức", "sang", "du_học", "tại", "nước", "Đức", "và", "thăm", "người_thân", "ở", "nước", "Anh"],
            "ner_tags": [label2id["O"], label2id["B-PER"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["B-LOC"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["B-LOC"]]
        },
        {
            # "Anh Nguyễn Văn Pháp và chị Lê Thị Nga ký hợp đồng xuất khẩu sang Pháp và Nga."
            "tokens": ["Anh", "Nguyễn_Văn_Pháp", "và", "chị", "Lê_Thị_Nga", "ký", "hợp_đồng", "sang", "nước", "Pháp", "và", "Nga"],
            "ner_tags": [label2id["O"], label2id["B-PER"], label2id["O"], label2id["O"], label2id["B-PER"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["B-LOC"], label2id["O"], label2id["B-LOC"]]
        },
        {
            # "Bác sĩ Trần Đức Anh làm việc tại Bệnh viện Bạch Mai ở Hà Nội."
            "tokens": ["Bác_sĩ", "Trần_Đức_Anh", "làm_việc", "tại", "Bệnh_viện", "Bạch_Mai", "ở", "Hà_Nội"],
            "ner_tags": [label2id["O"], label2id["B-PER"], label2id["O"], label2id["O"], label2id["B-ORG"], label2id["I-ORG"], label2id["O"], label2id["B-LOC"]]
        },
        {
            # "Bà Đặng Thị Mỹ là đại sứ Việt Nam tại Hoa Kỳ và thị trường Mỹ."
            "tokens": ["Bà", "Đặng_Thị_Mỹ", "là", "đại_sứ", "Việt_Nam", "tại", "Hoa_Kỳ", "và", "thị_trường", "Mỹ"],
            "ner_tags": [label2id["O"], label2id["B-PER"], label2id["O"], label2id["O"], label2id["B-LOC"], label2id["O"], label2id["B-LOC"], label2id["O"], label2id["O"], label2id["B-LOC"]]
        },
        {
            # "Cục trưởng Cục Quản lý Khám chữa bệnh Hà Anh Đức phát biểu tại Hà Nội."
            "tokens": ["Cục_trưởng", "Cục", "Quản_lý", "Khám", "chữa", "bệnh", "Hà_Anh_Đức", "phát_biểu", "tại", "Hà_Nội"],
            "ner_tags": [label2id["O"], label2id["B-ORG"], label2id["I-ORG"], label2id["I-ORG"], label2id["I-ORG"], label2id["I-ORG"], label2id["B-PER"], label2id["O"], label2id["O"], label2id["B-LOC"]]
        },
        # --- NHÓM 2: MẪU TIN TỨC CHÍNH TRỊ, KINH TẾ & ĐỊA DANH HÀNH CHÍNH ---
        {
            "tokens": ["Thủ_tướng", "Phạm_Minh_Chính", "thăm", "và", "làm_việc", "tại", "thành_phố", "Đà_Nẵng", "vào", "ngày", "15/08/2026"],
            "ner_tags": [label2id["O"], label2id["B-PER"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["B-LOC"], label2id["O"], label2id["O"], label2id["O"]]
        },
        {
            "tokens": ["Tập_đoàn", "Viettel", "ký_kết", "hợp_tác", "với", "Tập_đoàn", "FPT", "và", "Vingroup", "tại", "Hà_Nội"],
            "ner_tags": [label2id["O"], label2id["B-ORG"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["B-ORG"], label2id["O"], label2id["B-ORG"], label2id["O"], label2id["B-LOC"]]
        },
        {
            "tokens": ["Chủ_tịch", "Hồ_Chí_Minh", "đọc", "bản", "Tuyên_ngôn", "Độc_lập", "tại", "Quảng_trường", "Ba_Đình", "ngày", "02/09/1945"],
            "ner_tags": [label2id["O"], label2id["B-PER"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["B-LOC"], label2id["I-LOC"], label2id["O"], label2id["O"]]
        },
        {
            "tokens": ["Bệnh_viện", "Bạch_Mai", "nằm", "ở", "số", "78", "đường", "Giải_Phóng", "quận", "Đống_Đa", "Thành_phố", "Hà_Nội"],
            "ner_tags": [label2id["B-ORG"], label2id["I-ORG"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["B-LOC"], label2id["I-LOC"], label2id["B-LOC"], label2id["I-LOC"]]
        },
        {
            # "Chiều 18/8, Thủ tướng Chính phủ Lê Minh Hưng chủ trì Phiên họp Chính phủ tháng 8/2026."
            "tokens": ["Chiều", "18/8", ",", "Thủ_tướng", "Chính_phủ", "Lê_Minh_Hưng", "chủ_trì", "Phiên_họp", "Chính_phủ", "tháng", "8/2026", "trình", "Quốc_hội", "tại", "Kỳ_họp", "thứ", "2"],
            "ner_tags": [label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["B-ORG"], label2id["B-PER"], label2id["O"], label2id["O"], label2id["B-ORG"], label2id["O"], label2id["O"], label2id["O"], label2id["B-ORG"], label2id["O"], label2id["O"], label2id["O"], label2id["O"]]
        },
        {
            # "Ủy viên Bộ Chính trị, Bí thư Trung ương Đảng và Ban Bí thư họp chỉ đạo."
            "tokens": ["Ủy_viên", "Bộ_Chính_trị", ",", "Bí_thư", "Trung_ương", "Đảng", "và", "Ban_Bí_thư", "họp", "chỉ_đạo"],
            "ner_tags": [label2id["O"], label2id["B-ORG"], label2id["O"], label2id["O"], label2id["B-ORG"], label2id["I-ORG"], label2id["O"], label2id["B-ORG"], label2id["O"], label2id["O"]]
        },
        {
            # "Trường Đại học Bách Khoa Hà Nội công bố điểm chuẩn năm 2026"
            "tokens": ["Trường", "Đại_học", "Bách_Khoa", "Hà_Nội", "công_bố", "điểm", "chuẩn", "năm", "2026"],
            "ner_tags": [label2id["B-ORG"], label2id["I-ORG"], label2id["I-ORG"], label2id["I-ORG"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["O"]]
        }
    ]
    return data


def load_training_data(data_dir=None, vlsp_dir=None, wikiann_dir="data/wikiann_vi", stage="general", include_legal_xml=True):
    """Merge WikiANN, VLSP, and CoNLL-2003 (English) after normalizing to the shared label schema.

    ``vlsp_dir=None`` means "ask ``ner_common`` where VLSP actually is" (the corpus
    exists in two layouts). Passing a missing directory used to fall through to a
    handful of hand-written sample sentences, which silently produced a checkpoint
    trained on ~70 sentences instead of refusing to run.
    """
    train_data = []
    validation_data = []

    # 1. WikiANN (tiếng Việt)
    wikiann_path = os.path.abspath(wikiann_dir)
    wikiann_train = load_dataset_from_conll(os.path.join(wikiann_path, "train.conll"))
    wikiann_validation = load_dataset_from_conll(os.path.join(wikiann_path, "validation.conll"))
    if wikiann_train and wikiann_validation:
        train_data.extend(wikiann_train)
        validation_data.extend(wikiann_validation)
        print(f">>> WikiANN (VI): {len(wikiann_train)} train, {len(wikiann_validation)} validation")
    else:
        print(f"[CẢNH BÁO] Không đọc được WikiANN tại {wikiann_path}")

    # 2. VLSP (tiếng Việt) - dùng bộ phân giải đường dẫn chung
    if vlsp_dir:
        vlsp_path = os.path.abspath(vlsp_dir)
        vlsp_train = load_dataset_from_vlsp(os.path.join(vlsp_path, "train.json"))
        vlsp_validation = load_dataset_from_vlsp(os.path.join(vlsp_path, "valid.json"))
    else:
        layout = nc.resolve_vlsp()
        if layout is None:
            print(f"[CẢNH BÁO] {nc.VLSP_MISSING_HINT}")
            vlsp_train, vlsp_validation = [], []
        else:
            vlsp_train = load_dataset_from_vlsp(layout.train_path)
            # Split layout chỉ có test.json; dùng nó làm validation slice.
            vlsp_validation = load_dataset_from_vlsp(layout.holdout_path)
    if vlsp_train and vlsp_validation:
        train_data.extend(vlsp_train)
        validation_data.extend(vlsp_validation)
        print(f">>> VLSP (VI): {len(vlsp_train)} train, {len(vlsp_validation)} validation")

    # 3. CoNLL-2003 (tiếng Anh) - đọc từ file JSON
    if data_dir:
        conll_path = os.path.abspath(data_dir)
        conll_train = load_dataset_from_vlsp(os.path.join(conll_path, "train.json"))
        conll_validation = load_dataset_from_vlsp(os.path.join(conll_path, "valid.json"))
        if conll_train and conll_validation:
            train_data.extend(conll_train)
            validation_data.extend(conll_validation)
            print(f">>> CoNLL-2003 (EN): {len(conll_train)} train, {len(conll_validation)} validation")

    if stage == "legal" and include_legal_xml:
        legal_train = load_dataset_from_vlsp(
            os.path.join(os.path.dirname(__file__), "data", "legal_xml", "train.json")
        )
        legal_validation = load_dataset_from_vlsp(
            os.path.join(os.path.dirname(__file__), "data", "legal_xml", "valid.json")
        )
        if legal_validation is None:
            legal_validation = load_dataset_from_vlsp(
                os.path.join(os.path.dirname(__file__), "data", "legal_xml", "test.json")
            )
        if legal_train and legal_validation:
            print(
                f"[CẢNH BÁO] XML pháp lý đang thiếu annotation PER/LOC đầy đủ; "
                "giai đoạn này chỉ fine-tune miền văn bản và giữ nhãn gold hiện có."
            )
            train_data = legal_train
            validation_data = legal_validation
            print(f">>> Legal XML fine-tune: {len(legal_train)} train, {len(legal_validation)} validation")
        else:
            raise FileNotFoundError("Không nạp được train/validation XML pháp lý.")
    elif stage not in {"general", "legal"}:
        raise ValueError("stage phải là 'general' hoặc 'legal'")

    if train_data and validation_data:
        print(f">>> Hợp nhất: {len(train_data)} câu train, {len(validation_data)} câu validation")
        return train_data, validation_data

    raise FileNotFoundError(
        "Không nạp được dữ liệu huấn luyện nào (WikiANN/VLSP đều trống). "
        "Kiểm tra python_ai/data/wikiann_vi và VLSP trước khi fine-tune; "
        "dùng --force-sample nếu thật sự muốn train trên dữ liệu mẫu."
    )


def train_custom_hybrid(output_dir="./saved_custom_hybrid_ner", epochs=10, batch_size=16, learning_rate=3e-5, data_dir=None, vlsp_dir=None, wikiann_dir="data/wikiann_vi", gradient_accumulation_steps=1, stage="general", pretrained_model=None, include_legal_xml=True):
    nc.enable_utf8_console()
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print("=" * 70)
    print(f"BẮT ĐẦU HUẤN LUYỆN CUSTOM HYBRID NER: {MODEL_NAME} + Expert Rules")
    print(f"Epochs: {epochs} | Batch Size: {batch_size} | Learning Rate: {learning_rate}")
    print(f"Thiết bị: {device_name} | CUDA: {torch.cuda.is_available()}")
    print("=" * 70)

    # 1. Khởi tạo Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)

    # 2. Chuẩn bị Dataset
    train_data, validation_data = load_training_data(
        data_dir, vlsp_dir, wikiann_dir, stage=stage, include_legal_xml=include_legal_xml
    )
    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(validation_data)
    raw_datasets = DatasetDict({"train": train_dataset, "validation": val_dataset})

    # 3. Hàm căn chỉnh Subword và Nhãn IOB2
    def tokenize_and_align_labels(examples):
        input_ids = []
        attention_masks = []
        labels = []
        max_length = 256

        for words, word_labels in zip(examples["tokens"], examples["ner_tags"]):
            subtokens = []
            subtoken_labels = []
            for word, word_label in zip(words, word_labels):
                word_pieces = tokenizer.tokenize(word)
                if not word_pieces:
                    word_pieces = [tokenizer.unk_token]
                subtokens.extend(word_pieces)
                subtoken_labels.extend([word_label] * len(word_pieces))

            special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
            available_length = max_length - special_tokens
            subtokens = subtokens[:available_length]
            subtoken_labels = subtoken_labels[:available_length]
            token_ids = tokenizer.convert_tokens_to_ids(subtokens)
            token_ids = tokenizer.build_inputs_with_special_tokens(token_ids)
            label_ids = [-100] + subtoken_labels + [-100]

            input_ids.append(token_ids)
            attention_masks.append([1] * len(token_ids))
            labels.append(label_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_masks,
            "labels": labels,
        }

    tokenized_datasets = raw_datasets.map(tokenize_and_align_labels, batched=True)

    # 4. Metrics F1 Evaluation
    def compute_metrics(p):
        predictions, labels = p
        predictions = np.argmax(predictions, axis=2)

        true_predictions = [
            [LABEL_LIST[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [LABEL_LIST[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]

        f1 = f1_score(true_labels, true_predictions)
        return {"f1": f1}

    # 5. Khởi tạo Mô hình PhoBERT Token Classification
    model_source = pretrained_model or (MODEL_NAME if stage == "general" else output_dir)
    if stage == "legal" and not pretrained_model:
        raise ValueError("Fine-tune XML bắt buộc truyền --pretrained-model tới checkpoint tổng quát.")
    model = AutoModelForTokenClassification.from_pretrained(
        model_source,
        num_labels=len(LABEL_LIST),
        id2label=id2label,
        label2id=label2id
    )

    # 6. Cấu hình Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=epochs,
        weight_decay=0.01,
        logging_steps=5,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available()
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
    )

    print(">>> Đang huấn luyện...")
    trainer.train()

    print(f">>> Lưu mô hình tốt nhất vào: {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(">>> HUẤN LUYỆN HOÀN TẤT THÀNH CÔNG!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fine-tune PhoBERT NER trên dữ liệu VLSP + WikiANN")
    parser.add_argument("epochs", nargs="?", type=int, default=10)
    parser.add_argument("--data-dir", help="Tương thích ngược: ghi đè thư mục WikiANN")
    parser.add_argument("--wikiann-dir", default="data/wikiann_vi")
    parser.add_argument(
        "--vlsp-dir",
        default=None,
        help="Bỏ trống để tự dò data/vlsp hoặc data/vlsp_split (xem ner_common.resolve_vlsp)",
    )
    parser.add_argument("--output-dir", default="./saved_custom_hybrid_ner")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--stage", choices=["general", "legal"], default="general")
    parser.add_argument("--pretrained-model", help="Checkpoint tổng quát dùng làm nền cho fine-tune XML")
    parser.add_argument(
        "--include-legal-xml",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cho phép nạp XML ở stage legal; stage general luôn loại XML khỏi training.",
    )
    args = parser.parse_args()
    train_custom_hybrid(
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        data_dir=args.data_dir,
        wikiann_dir=args.wikiann_dir,
        vlsp_dir=args.vlsp_dir,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        stage=args.stage,
        pretrained_model=args.pretrained_model,
        include_legal_xml=args.include_legal_xml,
    )
