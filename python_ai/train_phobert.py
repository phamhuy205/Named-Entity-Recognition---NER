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

# 1. Định nghĩa tập nhãn chuẩn IOB2
LABEL_LIST = [
    "O",
    "B-PER", "I-PER",
    "B-ORG", "I-ORG",
    "B-LOC", "I-LOC",
    "B-TIME", "I-TIME",
    "B-ADDRESS", "I-ADDRESS",
    "B-MISC", "I-MISC"
]
label2id = {label: i for i, label in enumerate(LABEL_LIST)}
id2label = {i: label for i, label in enumerate(LABEL_LIST)}

MODEL_NAME = "vinai/phobert-base-v2"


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

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if current_tokens:
                    sentences.append({"tokens": current_tokens, "ner_tags": current_labels})
                    current_tokens = []
                    current_labels = []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    word = parts[0]
                    tag = parts[-1]
                    current_tokens.append(word)
                    current_labels.append(label2id.get(tag, label2id["O"]))

    if current_tokens:
        sentences.append({"tokens": current_tokens, "ner_tags": current_labels})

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
            "ner_tags": [label2id["O"], label2id["B-PER"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["B-LOC"], label2id["O"], label2id["B-TIME"], label2id["I-TIME"]]
        },
        {
            "tokens": ["Tập_đoàn", "Viettel", "ký_kết", "hợp_tác", "với", "Tập_đoàn", "FPT", "và", "Vingroup", "tại", "Hà_Nội"],
            "ner_tags": [label2id["O"], label2id["B-ORG"], label2id["O"], label2id["O"], label2id["O"], label2id["O"], label2id["B-ORG"], label2id["O"], label2id["B-ORG"], label2id["O"], label2id["B-LOC"]]
        },
        {
            "tokens": ["Chủ_tịch", "Hồ_Chí_Minh", "đọc", "bản", "Tuyên_ngôn", "Độc_lập", "tại", "Quảng_trường", "Ba_Đình", "ngày", "02/09/1945"],
            "ner_tags": [label2id["O"], label2id["B-PER"], label2id["O"], label2id["O"], label2id["B-MISC"], label2id["I-MISC"], label2id["O"], label2id["B-LOC"], label2id["I-LOC"], label2id["B-TIME"], label2id["I-TIME"]]
        },
        {
            "tokens": ["Bệnh_viện", "Bạch_Mai", "nằm", "ở", "số", "78", "đường", "Giải_Phóng", "quận", "Đống_Đa", "Thành_phố", "Hà_Nội"],
            "ner_tags": [label2id["B-ORG"], label2id["I-ORG"], label2id["O"], label2id["O"], label2id["B-ADDRESS"], label2id["I-ADDRESS"], label2id["I-ADDRESS"], label2id["I-ADDRESS"], label2id["B-LOC"], label2id["I-LOC"], label2id["B-LOC"], label2id["I-LOC"]]
        },
        {
            # "Chiều 18/8, Thủ tướng Chính phủ Lê Minh Hưng chủ trì Phiên họp Chính phủ tháng 8/2026."
            "tokens": ["Chiều", "18/8", ",", "Thủ_tướng", "Chính_phủ", "Lê_Minh_Hưng", "chủ_trì", "Phiên_họp", "Chính_phủ", "tháng", "8/2026", "trình", "Quốc_hội", "tại", "Kỳ_họp", "thứ", "2"],
            "ner_tags": [label2id["B-TIME"], label2id["I-TIME"], label2id["O"], label2id["O"], label2id["B-ORG"], label2id["B-PER"], label2id["O"], label2id["O"], label2id["B-ORG"], label2id["B-TIME"], label2id["I-TIME"], label2id["O"], label2id["B-ORG"], label2id["O"], label2id["B-TIME"], label2id["I-TIME"], label2id["I-TIME"]]
        },
        {
            # "Ủy viên Bộ Chính trị, Bí thư Trung ương Đảng và Ban Bí thư họp chỉ đạo."
            "tokens": ["Ủy_viên", "Bộ_Chính_trị", ",", "Bí_thư", "Trung_ương", "Đảng", "và", "Ban_Bí_thư", "họp", "chỉ_đạo"],
            "ner_tags": [label2id["O"], label2id["B-ORG"], label2id["O"], label2id["O"], label2id["B-ORG"], label2id["I-ORG"], label2id["O"], label2id["B-ORG"], label2id["O"], label2id["O"]]
        },
        {
            # "Trường Đại học Bách Khoa Hà Nội công bố điểm chuẩn năm 2026"
            "tokens": ["Trường", "Đại_học", "Bách_Khoa", "Hà_Nội", "công_bố", "điểm", "chuẩn", "năm", "2026"],
            "ner_tags": [label2id["B-ORG"], label2id["I-ORG"], label2id["I-ORG"], label2id["I-ORG"], label2id["O"], label2id["O"], label2id["O"], label2id["B-TIME"], label2id["I-TIME"]]
        }
    ]
    return data


def train_phobert(output_dir="./saved_phobert_ner", epochs=10, batch_size=16, learning_rate=3e-5):
    print("=" * 70)
    print(f"BẮT ĐẦU HUẤN LUYỆN PHOBERT NER: {MODEL_NAME}")
    print(f"Epochs: {epochs} | Batch Size: {batch_size} | Learning Rate: {learning_rate}")
    print("=" * 70)

    # 1. Khởi tạo Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)

    # 2. Chuẩn bị Dataset
    train_data = create_sample_training_data()
    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(train_data)
    raw_datasets = DatasetDict({"train": train_dataset, "validation": val_dataset})

    # 3. Hàm căn chỉnh Subword và Nhãn IOB2
    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(
            examples["tokens"],
            truncation=True,
            is_split_into_words=True,
            max_length=256,
            padding="max_length"
        )

        labels = []
        for i, label in enumerate(examples["ner_tags"]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100) # Token đặc biệt (<s>, </s>, <pad>)
                elif word_idx != previous_word_idx:
                    label_ids.append(label[word_idx])
                else:
                    # Các subwords tiếp theo của cùng 1 từ
                    label_ids.append(label[word_idx])
                previous_word_idx = word_idx
            labels.append(label_ids)

        tokenized_inputs["labels"] = labels
        return tokenized_inputs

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
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_LIST),
        id2label=id2label,
        label2id=label2id
    )

    # 6. Cấu hình Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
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
        tokenizer=tokenizer,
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
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    train_phobert(epochs=epochs)
