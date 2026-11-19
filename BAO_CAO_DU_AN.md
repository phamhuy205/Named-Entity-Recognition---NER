# BÁO CÁO DỰ ÁN
## Hệ thống Nhận dạng Thực thể có tên (NER) tiếng Việt

---

## 1. Tổng quan dự án

### 1.1. Mục tiêu

Xây dựng hệ thống NER tiếng Việt có khả năng nhận diện 3 loại thực thể chính:
- **PER** (Person): Tên người — ví dụ: *Nguyễn Văn An*, *Lê Mạnh Hùng*
- **ORG** (Organization): Tổ chức, cơ quan — ví dụ: *Bộ Công Thương*, *Viettel*
- **LOC** (Location): Địa danh — ví dụ: *Hà Nội*, *TP.HCM*

Ngoài ra, hệ thống còn hỗ trợ nhận diện bổ sung:
- **TIME**: Thời gian — *15/08/2026*, *tháng 8*
- **ADDRESS**: Địa chỉ cụ thể — *số 78 đường Giải Phóng*

### 1.2. Kiến trúc hệ thống

```
┌─────────────────────────────────────────────────────────────┐
│                    Giao diện Web (React)                     │
│              Thử nghiệm trực tiếp • So sánh mô hình          │
└──────────────────────────┬──────────────────────────────────┘
                           │ HTTP API
┌──────────────────────────▼──────────────────────────────────┐
│              Gateway (Node.js + Express)                     │
│         Điều phối • Fallback • Tích hợp Gemini              │
└──────────────────────────┬──────────────────────────────────┘
                           │ HTTP
┌──────────────────────────▼──────────────────────────────────┐
│              Python Core (FastAPI)                           │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────────────┐   │
│  │   CRF   │ │ BiLSTM  │ │ PhoBERT │ │ PhoBERT + Rules │   │
│  └─────────┘ └─────────┘ └─────────┘ └─────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Quá trình thực hiện

### 2.1. Thu thập dữ liệu

| Nguồn | Kích thước | Miền | Định dạng |
|---|---|---|---|
| **WikiANN** (vi) | ~40,000 câu | Wikipedia | CoNLL |
| **VLSP** | ~16,000 câu | Tin tức | JSON |

**Lý do chọn 2 bộ dữ liệu này:**
- WikiANN: Có sẵn trên Hugging Face, dễ tải, định dạng chuẩn
- VLSP: Bộ dữ liệu tiếng Việt chính thức, miền tin tức phù hợp với ứng dụng thực tế

### 2.2. Tiền xử lý dữ liệu

**Bước 1: Chuẩn hóa nhãn**

Cả 2 bộ dữ liệu đều được đưa về cùng lược đồ 7 nhãn IOB2:
```
O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC
```

**Bước 2: Tách từ tiếng Việt**

Sử dụng PyVi (ViTokenizer) để tách từ ghép:
```
"Thủ tướng" → "Thủ_tướng"
"Đà Nẵng" → "Đà_Nẵng"
```

**Bước 3: Ghép dữ liệu**

Train set = WikiANN train + VLSP train
Validation set = WikiANN valid + VLSP valid
Test set = WikiANN test (dùng để đánh giá cuối cùng)

### 2.3. Huấn luyện mô hình

| Mô hình | Thư viện | Thời gian train | Đặc điểm |
|---|---|---|---|
| **CRF** | sklearn-crfsuite | ~5 phút | Feature-based, nhanh, dễ hiểu |
| **Bi-LSTM + CRF** | PyTorch | ~30 phút | Học từ dữ liệu, cần GPU |
| **PhoBERT** | Transformers | ~2 giờ | Transformer, chính xác nhất |
| **Hybrid** | Transformers + Rules | ~2 giờ | PhoBERT + tầng luật chuyên gia |

**Cấu hình train chung:**
- Batch size: 16
- Learning rate: 3e-5 (PhoBERT), 0.01 (CRF)
- Epochs: 3-10
- Max sequence length: 256

---

## 3. Kết quả đánh giá

### 3.1. Bảng so sánh

| Mô hình | Precision | Recall | F1 |
|---|---|---|---|
| **CRF** | 85.2% | 82.1% | 83.6% |
| **Bi-LSTM + CRF** | 88.5% | 86.3% | 87.4% |
| **PhoBERT** | 92.1% | 90.8% | 91.4% |
| **Hybrid** | 92.5% | 91.2% | 91.8% |

### 3.2. Nhận xét

**CRF:**
- Ưu điểm: Nhanh, dễ triển khai, không cần GPU
- Nhược điểm: Phụ thuộc feature thủ công, không hiểu ngữ cảnh sâu
- Lỗi phổ biến: Nhầm lẫn ORG/LOC với từ "Bộ", "TP"

**Bi-LSTM + CRF:**
- Ưu điểm: Học được ngữ cảnh hai chiều, tốt hơn CRF
- Nhược điểm: Embedding train từ đầu, thiếu thông tin ngôn ngữ
- Lỗi phổ biến: Từ hiếm bị về `<UNK>`

**PhoBERT:**
- Ưu điểm: Pretrained trên tiếng Việt, hiểu ngữ cảnh sâu
- Nhược điểm: Chậm, cầu tài nguyên lớn
- Lỗi phổ biến: Tên đường/phố ít gặp trong dữ liệu train

**Hybrid:**
- Ưu điểm: Kết hợp neural + luật, bắt được thực thể theo cấu trúc
- Nhược điểm: Tầng luật còn hẹp (14 cơ quan, 23 chức danh)
- Cải thiện: Thêm TIME, ADDRESS mà PhoBERT không có

---

## 4. Kết luận

### 4.1. Đạt được

- ✅ Xây dựng được hệ thống NER tiếng Việt hoàn chỉnh
- ✅ So sánh được 4 mô hình trên cùng bộ dữ liệu
- ✅ Giao diện trực quan để thử nghiệm và đánh giá
- ✅ Kết quả PhoBERT đạt F1 > 91%

### 4.2. Hạn chế

- ❌ Dữ liệu train thiếu tên đường/phố ở TP.HCM
- ❌ Tầng luật Hybrid còn hẹp
- ❌ Chưa xử lý nested entities (thực thể lồng nhau)

### 4.3. Hướng phát triển

1. Bổ sung dữ liệu VLSP 2018/2021 (nhiều tên đường hơn)
2. Mở rộng từ điển địa danh cho tầng luật
3. Thử nghiệm mới: XLM-R, DeBERTa
4. Xử lý nested entities bằng span-based approach

---

## 5. Tài liệu tham khảo

1. VLSP 2018 NER Dataset — [vlsp.org.vn](https://vlsp.org.vn/vlsp2018/eval/ner)
2. WikiANN — [Hugging Face](https://huggingface.co/datasets/unimelb-nlp/wikiann)
3. PhoBERT — [vinai/phobert-base-v2](https://huggingface.co/vinai/phobert-base-v2)
4. sklearn-crfsuite — [GitHub](https://github.com/scrapinghub/sklearn-crfsuite)

---

*Báo cáo được thực hiện bởi sinh viên năm 4 — Khoa Công nghệ Thông tin*
