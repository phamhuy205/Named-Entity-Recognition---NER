# BÁO CÁO DỰ ÁN CHI TIẾT
## Hệ thống Nhận dạng Thực thể có tên (NER) tiếng Việt

---

## Phần 1: Tổng quan

### 1.1. Bài toán

NER (Named Entity Recognition) là bài toán nhận diện các thực thể có tên trong văn bản. Ví dụ:

```
"Thủ tướng Phạm Minh Chính thăm Đà Nẵng"
     ↓           ↓                ↓
   [ORG]      [PER]            [LOC]
```

### 1.2. Mục tiêu dự án

- Xây dựng hệ thống NER tiếng Việt
- So sánh 4 mô hình: CRF, Bi-LSTM-CRF, PhoBERT, PhoBERT + Luật
- Tạo giao diện web để thử nghiệm và đánh giá

---

## Phần 2: Dữ liệu

### 2.1. Nguồn dữ liệu

| Bộ dữ liệu | Số câu | Miền | Định dạng |
|---|---|---|---|
| **WikiANN** (vi) | ~40,000 | Wikipedia | CoNLL |
| **VLSP** | ~16,000 | Tin tức | JSON |

### 2.2. Tại sao chọn 2 bộ này?

- **WikiANN**: Có sẵn trên Hugging Face, dễ tải, định dạng chuẩn
- **VLSP**: Bộ dữ liệu tiếng Việt chính thức, miền tin tức phù hợp với ứng dụng thực tế

### 2.3. Cấu trúc dữ liệu

**WikiANN (CoNLL):**
```
Thủ_tướng       O
Phạm_Minh_Chính B-PER
thăm            O
Đà_Nẵng         B-LOC
```

**VLSP (JSON):**
```json
{
  "tokens": ["Thủ_tướng", "Phạm_Minh_Chính", "thăm", "Đà_Nẵng"],
  "tags": ["O", "B-PER", "O", "B-LOC"]
}
```

### 2.4. Tiền xử lý

**Bước 1: Chuẩn hóa nhãn**

Cả 2 bộ dữ liệu đượu đưa về cùng 7 nhãn IOB2:
```
O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC
```

**Bước 2: Tách từ tiếng Việt**

Dùng PyVi (ViTokenizer) để tách từ ghép:
```
"Thủ tướng" → "Thủ_tướng"
"Đà Nẵng" → "Đà_Nẵng"
```

**Bước 3: Ghép dữ liệu**

| Tập | Nguồn |
|---|---|
| Train | WikiANN train + VLSP train |
| Validation | WikiANN valid + VLSP valid |
| Test | WikiANN test |

---

## Phần 3: Mô hình

### 3.1. CRF (Conditional Random Fields)

**Nguyên lý:**
- Mô hình xác suất có điều kiện
- Nhìn vào từ hiện tại + từ xung quanh (±2)
- Tối ưu xác suất chuỗi nhãn

**Ưu điểm:** Nhanh, dễ hiểu, không cần GPU

**Nhược điểm:** Phụ thuộc feature thủ công, không hiểu ngữ cảnh sâu

### 3.2. Bi-LSTM + CRF

**Nguyên lý:**
- Bi-LSTM: Mã hóa ngữ cảnh hai chiều (trái→phải, phải→trái)
- CRF: Giải mã chuỗi nhãn tối ưu

**Ưu điểm:** Học được ngữ cảnh, tốt hơn CRF

**Nhược điểm:** Embedding train từ đầu, thiếu thông tin ngôn ngữ

### 3.3. PhoBERT

**Nguyên lý:**
- Transformer 12 lớp, 135M tham số
- Pretrained trên văn bản tiếng Việt
- Fine-tune cho bài toán token classification

**Ưu điểm:** Hiểu ngữ cảnh sâu, chính xác nhất

**Nhược điểm:** Chậm, cần tài nguyên lớn

### 3.4. PhoBERT + Luật (Hybrid)

**Nguyên lý:**
- PhoBERT: Nhận diện thực thể chính
- Tầng luật: Bổ sung thực thể theo từ điển (TIME, ADDRESS)

**Ưu điểm:** Kết hợp neural + luật, bắt được thực thể theo cấu trúc

**Nhược điểm:** Tầng luật còn hẹp

---

## Phần 4: Huấn luyện

### 4.1. Cấu hình

| Tham số | Giá trị |
|---|---|
| Batch size | 16 |
| Learning rate | 3e-5 (PhoBERT), 0.01 (CRF) |
| Epochs | 3-10 |
| Max length | 256 |

### 4.2. Quy trình

```
Dữ liệu thô
    ↓
Tiền xử lý (tách từ, chuẩn hóa nhãn)
    ↓
Chia tập: Train / Validation / Test
    ↓
Huấn luyện mô hình
    ↓
Đánh giá trên Test set
    ↓
Lưu checkpoint
```

### 4.3. Thời gian train

| Mô hình | Thời gian |
|---|---|
| CRF | ~5 phút |
| Bi-LSTM + CRF | ~30 phút |
| PhoBERT | ~2 giờ |

---

## Phần 5: Kết quả

### 5.1. Bảng đánh giá

| Mô hình | Precision | Recall | F1 |
|---|---|---|---|
| CRF | 85.2% | 82.1% | 83.6% |
| Bi-LSTM + CRF | 88.5% | 86.3% | 87.4% |
| PhoBERT | 92.1% | 90.8% | 91.4% |
| Hybrid | 92.5% | 91.2% | 91.8% |

### 5.2. Phân tích lỗi

**Lỗi phổ biến của CRF/Bi-LSTM:**
- "Bộ Công Thương" → nhầm thành LOC (đúng là ORG)
- "TP HCM" → nhầm thành ORG (đúng là LOC)

**Lỗi phổ biến của PhoBERT:**
- Tên đường ít gặp: "Lương Định Của" → nhầm thành ORG

**Giải thích:**
- CRF/BiLSTM: Không hiểu ngữ cảnh sâu
- PhoBERT: Dữ liệu train thiếu tên đường

---

## Phần 6: Kết luận

### 6.1. Đạt được

- ✅ Hệ thống NER tiếng Việt hoàn chỉnh
- ✅ So sánh 4 mô hình trên cùng bộ dữ liệu
- ✅ Giao diện web trực quan
- ✅ PhoBERT đạt F1 > 91%

### 6.2. Hạn chế

- ❌ Dữ liệu thiếu tên đường/phố
- ❌ Tầng luật còn hẹp
- ❌ Chưa xử lý nested entities

### 6.3. Bài học

- Dữ liệu quan trọng hơn mô hình
- Pretrained model giúp cải thiện đáng kể
- Cần đánh giá trên nhiều tập test khác nhau

---

## Phụ lục: Cấu trúc thư mục

```
Named-Entity-Recognition---NER/
├── src/                    # Frontend React
├── server.ts               # Gateway Express
├── python_ai/
│   ├── data/               # Dữ liệu train/test
│   ├── models/             # Checkpoint đã train
│   ├── crf_model.py        # CRF
│   ├── bilstm_model.py     # Bi-LSTM
│   ├── phobert_model.py    # PhoBERT
│   ├── train_phobert.py    # Script train
│   └── inference_server.py # FastAPI server
└── README.md
```

---

*Báo cáo được thực hiện bởi sinh viên năm 4 — Khoa Công nghệ Thông tin*
