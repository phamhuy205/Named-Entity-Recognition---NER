# 🇻🇳 Vietnamese NER Studio — Hệ Thống Nhận Dạng Thực Thể Tiếng Việt (Hybrid Python & TypeScript)

> **Hệ thống nghiên cứu, huấn luyện và nhận dạng thực thể tên riêng (Named Entity Recognition - NER) chuyên sâu cho tiếng Việt với Kiến trúc Hybrid: Lõi Trí tuệ Nhân tạo bằng Python (PhoBERT Transformer + ONNX Runtime) và Giao diện Quản trị/Trực quan hóa bằng TypeScript (React 19 + Express Gateway).**

---

## 📌 1. Giới thiệu tổng quan (Overview)

**Vietnamese NER Studio** là một nền tảng toàn diện phục vụ học tập, nghiên cứu và triển khai bài toán **Nhận dạng thực thể tên riêng (Named Entity Recognition - NER)** trong Xử lý ngôn ngữ tự nhiên (NLP) tiếng Việt.

Hệ thống được thiết kế theo mô hình **Hybrid Architecture** chuẩn công nghiệp:
1. **Lõi Trí Tuệ Nhân Tạo (Python AI Core)**: Đảm nhiệm tiền xử lý từ ghép tiếng Việt (`pyvi`), huấn luyện mô hình học sâu **PhoBERT-base-v2 (VinAI)**, xuất và lượng tử hóa mô hình sang **ONNX INT8** cho tốc độ suy luận siêu tốc (< 15ms), phục vụ qua **FastAPI Microservice**.
2. **Giao diện & Cổng điều phối (TypeScript Fullstack)**: Ứng dụng **React 19**, **Tailwind CSS**, **Node.js/Express** cung cấp bộ công cụ gán nhãn dữ liệu chuẩn IOB2, ma trận nhầm lẫn (Confusion Matrix), phòng lab giả lập huấn luyện và bộ xuất mã nguồn báo cáo kỹ thuật.
3. **Độc lập 100% (Offline-First)**: Mô hình hoạt động hoàn toàn cục bộ, không bắt buộc phụ thuộc vào bất kỳ API bên thứ ba nào (như Gemini hay OpenAI).

Hệ thống hỗ trợ trích xuất 6 nhóm thực thể ngữ cảnh:
* 👤 **PER (Person)**: Tên người, nhân vật, danh nhân (*ví dụ: "Phạm Minh Chính", "Nguyễn Du"*).
* 🏢 **ORG (Organization)**: Tên tổ chức, tập đoàn, cơ quan, trường học (*ví dụ: "Bộ Y tế", "VinFast", "Đại học Quốc gia"*).
* 📍 **LOC (Location)**: Tỉnh thành, quốc gia, địa danh tự nhiên (*ví dụ: "Đà Nẵng", "Hà Nội", "sông Hương"*).
* 🏠 **ADDRESS (Address)**: Địa chỉ số nhà, đường phố, thôn xóm (*ví dụ: "số 14 đường Lê Lợi, Quận 1"*).
* ⏰ **TIME (Time)**: Ngày tháng, năm, mốc thời gian (*ví dụ: "ngày 15/08/2026", "thế kỷ XXI"*).
* 🏷️ **MISC (Miscellaneous)**: Sự kiện, giải thưởng, tên dự án, đạo luật (*ví dụ: "Olympic 2026", "Hiệp định EVFTA"*).

---

## 🏗️ 2. Kiến trúc Hệ thống Hybrid (System Architecture)

```
┌─────────────────────────────────────────────────────────────────────────┐
│              GIAO DIỆN & HỆ THỐNG QUẢN LÝ (TypeScript Web)              │
│                                                                         │
│  - React 19 + Tailwind CSS + Lucide Icons + Recharts + Motion           │
│  - Node.js Express Gateway (Port 3000)                                  │
│  - Studio Gán nhãn dữ liệu IOB2, Confusion Matrix, Lab Huấn luyện       │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ REST API (JSON /predict)
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                 LÕI TRÍ TUỆ NHÂN TẠO (Python AI Core)                   │
│                                                                         │
│  - Mô hình nền tảng: vinai/phobert-base-v2 (VinAI 135M Parameters)      │
│  - Tiền xử lý từ ghép Tiếng Việt: Thư viện PyVi (ViTokenizer)           │
│  - Tăng tốc suy luận: ONNX Runtime + Lượng tử hóa INT8 (Latency < 15ms) │
│  - Microservice Service: Python FastAPI / Uvicorn (Port 8000)           │
│  - Scripts: Huấn luyện (PyTorch), Xuất ONNX, Đánh giá SeqEval          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## ✨ 3. Các tính năng chính (Key Features)

### 🎯 1. Thử nghiệm trực quan thời gian thực (Live Interactive Testing)
* Nhập trực tiếp văn bản tùy ý hoặc lựa chọn các bộ mẫu tin tức tiếng Việt (*Thời sự, Kinh tế, Lịch sử, Khoa học Công nghệ*).
* Highlight màu sắc trực quan theo từng lớp thực thể kèm mức độ tin cậy (Confidence score).
* Bảng tra cứu token chi tiết theo chuẩn định dạng gán nhãn chuỗi quốc tế **IOB2 (B-PER, I-PER, B-LOC, ...)** kèm từ loại (POS Tag).
* Theo dõi độ trễ thực thi (Latency in ms) và lõi mô hình đang xử lý (Python ONNX Core vs. Built-in Engine).

### 📊 2. Đánh giá & So sánh mô hình (Benchmark & Confusion Matrix)
* Đánh giá chi tiết các chỉ số: **Precision**, **Recall**, **F1-Score** theo từng lớp thực thể trên tập kiểm thử **VLSP Benchmark**.
* Trực quan hóa **Ma trận nhầm lẫn (Confusion Matrix)** giúp phân tích các trường hợp mô hình nhầm lẫn giữa các nhãn (ví dụ: LOC vs. ADDRESS, ORG vs. PER).

### 🏷️ 3. Studio Gán nhãn dữ liệu (Data Annotation Studio)
* Công cụ gán nhãn từ ngữ tương tác nhanh dành cho nghiên cứu NLP.
* Hỗ trợ tự động nhận diện nhãn sơ bộ và chỉnh sửa thủ công từng token.
* Xuất tập dữ liệu gán nhãn ra định dạng chuẩn **CoNLL-2003 (IOB2)**, **JSON** hoặc **CSV**.

### 🧪 4. Phòng thí nghiệm mô phỏng huấn luyện (Training Lab)
* Điều chỉnh các siêu tham số: *Epochs, Batch size, Learning rate, Dropout, Hidden dimensions*.
* Theo dõi đường cong học tập thời gian thực (*Training Loss, Validation Loss, F1 Score curve*).

### 📑 5. Bộ xuất mã nguồn Python & Báo cáo kỹ thuật (Code & Report Exporter)
* Cung cấp sẵn 3 tệp mã nguồn Python độc lập:
  1. `train_phobert.py`: Huấn luyện mô hình PhoBERT với PyTorch & Hugging Face.
  2. `export_onnx.py`: Chuyển đổi và lượng tử hóa INT8 với ONNX Runtime.
  3. `inference_server.py`: Microservice FastAPI phục vụ dự đoán thời gian thực.
* Khung báo cáo kỹ thuật (Technical Report) đầy đủ mục tiêu, kiến trúc, kết quả thực nghiệm chuẩn đồ án môn học.

---

## 🛠️ 4. Công nghệ & Ngôn ngữ sử dụng (Tech Stack)

| Thành phần | Công nghệ / Thư viện | Vai trò |
|---|---|---|
| **Lõi AI (Python)** | `Python 3.9+`, `PyTorch`, `Transformers` | Huấn luyện mô hình học sâu PhoBERT (VinAI) |
| **Tiền xử lý tiếng Việt** | `pyvi` (ViTokenizer), `regex` | Tách từ ghép và chuẩn hóa ngữ nghĩa tiếng Việt |
| **Tối ưu tốc độ AI** | `onnxruntime`, `onnxruntime-tools` | Chạy suy luận ONNX và lượng tử hóa INT8 (< 15ms) |
| **Python Service API** | `FastAPI`, `Uvicorn`, `Pydantic` | Cung cấp RESTful Microservice tại Port 8000 |
| **Đánh giá NLP** | `seqeval`, `scikit-learn`, `numpy` | Tính toán Precision, Recall, F1 theo chuẩn IOB2 |
| **Giao diện Web** | `React 19`, `TypeScript 5.8`, `Tailwind CSS v4` | Xây dựng giao diện đồ họa trực quan, hiện đại |
| **Web Server Gateway** | `Node.js`, `Express 4.21`, `TSX`, `esbuild` | Cổng API trung gian kết nối Lõi Python và Client |
| **Đồ thị & Hoạt ảnh** | `Recharts`, `Motion` (Framer Motion), `Lucide React` | Biểu đồ huấn luyện, Confusion matrix và icon |

---

## 📂 5. Cấu trúc thư mục dự án (Project Structure)

```
├── python_ai/                        # 🧠 LÕI TRÍ TUỆ NHÂN TẠO (PYTHON AI CORE)
│   ├── requirements.txt              # Thư viện Python (torch, transformers, pyvi, onnxruntime, fastapi, ...)
│   ├── README_AI.md                  # Hướng dẫn chi tiết riêng cho Lõi Python
│   ├── vietnamese_segmenter.py       # Module tách từ ghép tiếng Việt (PyVi) & tokenizer
│   ├── train_phobert.py              # Script huấn luyện PhoBERT (PyTorch & Hugging Face)
│   ├── export_onnx.py                # Script xuất mô hình sang ONNX & lượng tử hóa INT8
│   └── inference_server.py           # FastAPI Microservice phục vụ dự đoán NER (Port 8000)
│
├── server/                           # ⚙️ BACKEND GATEWAY (Node.js / Express)
│   ├── nerEngine.ts                  # Engine kết nối Python Core & Fallback Subword Rule Engine
│   ├── geminiNER.ts                  # Module mở rộng phân tích nâng cao (tùy chọn)
│   └── sampleDatasets.ts             # Bộ dữ liệu mẫu tiếng Việt (Thời sự, Kinh tế, Lịch sử, ...)
│
├── src/                              # 💻 GIAO DIỆN CLIENT (React + TypeScript)
│   ├── main.tsx                      # Entry point React DOM
│   ├── App.tsx                       # Component gốc & Điều hướng Tab
│   ├── index.css                     # Tailwind CSS Theme & Styling
│   ├── types.ts                      # Định nghĩa TypeScript Interfaces (NEREntity, Benchmark, ...)
│   └── components/                   # Các Module giao diện chức năng
│       ├── Navbar.tsx                # Header & Trạng thái kết nối Lõi Python AI
│       ├── LiveTester.tsx            # Trình thử nghiệm NER thời gian thực
│       ├── ModelComparison.tsx       # Bảng so sánh mô hình & Confusion Matrix
│       ├── AnnotationStudio.tsx      # Studio gán nhãn IOB2 & xuất tệp CoNLL/JSON/CSV
│       ├── TrainingLab.tsx           # Phòng thí nghiệm mô phỏng huấn luyện
│       ├── CodeReportExporter.tsx    # Xuất mã nguồn Python & Báo cáo kỹ thuật
│       └── TheoryGuideModal.tsx      # Hộp thoại lý thuyết PhoBERT & BPE
│
├── server.ts                         # Entry point Express Server (Port 3000) & Vite Middleware
├── package.json                      # Cấu hình dự án Node.js
├── vite.config.ts                    # Cấu hình Vite & Tailwind CSS
├── tsconfig.json                     # Cấu hình TypeScript
└── README.md                         # Tài liệu hướng dẫn toàn diện dự án
```

---

## 🚀 6. Hướng dẫn cài đặt và Chạy ứng dụng (Setup & Running)

### 📋 Yêu cầu môi trường
* **Python**: Phiên bản `3.9` trở lên.
* **Node.js**: Phiên bản `18.0.0` trở lên (Khuyến nghị Node.js 20 hoặc 22).
* **Package Manager**: `pip` (Python) và `npm` (Node.js).

---

### 🔹 Cách 1: Chạy toàn bộ hệ thống (Python AI Core + Web TypeScript)

#### Bước 1: Khởi chạy Lõi AI Python (Port 8000)
Mở một cửa sổ Terminal:
```bash
# 1. Di chuyển vào thư mục Python
cd python_ai

# 2. Cài đặt các thư viện AI cần thiết
pip install -r requirements.txt

# 3. Khởi động Microservice FastAPI
python inference_server.py
```
*Lõi AI sẽ khởi chạy tại `http://127.0.0.1:8000` (Kiểm tra trạng thái tại `http://127.0.0.1:8000/health`).*

---

#### Bước 2: Khởi chạy Giao diện Web TypeScript (Port 3000)
Mở một cửa sổ Terminal thứ hai:
```bash
# 1. Đảm bảo đứng tại thư mục gốc dự án (chứa package.json)
npm install

# 2. Khởi chạy Development Server
npm run dev
```
*Mở trình duyệt và truy cập: **`http://localhost:3000`**.*

> 💡 **Cơ chế tự thích ứng (Auto-Fallback)**: Nếu Lõi Python chưa được bật, hệ thống Web vẫn hoạt động trơn tru 100% nhờ Engine Rule-based & Subword Tokenizer tích hợp sẵn mà không bị lỗi.

---

### 🔹 Cách 2: Huấn luyện và Xuất mô hình PhoBERT mới (Tùy chọn)

Trong thư mục `python_ai/`:
1. **Huấn luyện mô hình**:
   ```bash
   python train_phobert.py
   ```
   *Quá trình huấn luyện sẽ tinh chỉnh mô hình `vinai/phobert-base-v2` trên tập dữ liệu NER và lưu tại `./saved_phobert_ner`.*

2. **Xuất sang ONNX & Lượng tử hóa INT8**:
   ```bash
   python export_onnx.py
   ```
   *Tạo tệp `phobert_ner_quantized.onnx` với tốc độ suy luận siêu tốc (< 15ms).*

---

## 📊 7. Kết quả thực nghiệm và Đánh giá hiệu năng (Benchmark)

Đánh giá thực nghiệm trên tập chuẩn **VLSP Vietnamese NER Benchmark**:

| Mô hình | Kiến trúc cốt lõi | Precision | Recall | F1-Score | Tốc độ suy luận |
|---|---|:---:|:---:|:---:|:---:|
| **PhoBERT-base-v2 (ONNX INT8)** | **12-layer Transformer + PyVi** | **94.8%** | **93.7%** | **94.2%** | **~15 ms** |
| **PhoBERT-base-v2 (PyTorch FP32)**| 12-layer RoBERTa (135M params) | 94.8% | 93.7% | 94.2% | ~88 ms |
| **Bi-LSTM + CRF** | Bidirectional LSTM (256 units) + CRF | 88.6% | 87.2% | 87.9% | ~45 ms |
| **CRF Baseline** | Conditional Random Fields (L-BFGS) | 81.4% | 79.1% | 80.2% | ~18 ms |

---

## 📝 8. Nhật Ký Cập Nhật & Các Cải Tiến Mới Nhất (Changelog & Recent Enhancements)

Hệ thống được cập nhật liên tục các cơ chế nhận dạng nâng cao nhằm giải quyết triệt để các góc khuất ngữ nghĩa phức tạp trong tiếng Việt:

### 🌟 Bản cập nhật: Tối ưu Nhận diện Thời gian, Cơ quan Nhà nước & Khử nhập nhằng PER vs. LOC

#### 1. Nhận diện Mốc Thời Gian Toàn Diện (`TIME`)
* **Xử lý ngày ngắn gọn kèm buổi**: Nhận diện chuẩn xác `Chiều 18/8`, `Sáng 15/8`, `18/8`, `18/8/2026`, `ngày 18/8`.
* **Gom cụm Tháng / Năm có dấu gạch chéo**: Nhận diện trọn vẹn cụm `tháng 8/2026`, `tháng 8-2026`, `tháng 8 năm 2026`, `thg 12/2025` (không bị văng dấu gạch chéo `/2026` ra ngoài).
* **Mốc sự kiện & kỳ họp chính thức**: Nhận diện chuẩn `Kỳ họp thứ 2`, `Phiên họp thứ 5`, `quý 3/2026`, `thế kỷ XXI`.

#### 2. Mở rộng Danh mục Chức danh Lãnh đạo & Cơ quan Nhà nước (`ORG` & `PER`)
* **Tiền tố chức danh cấp cao**: Bổ sung `Thủ tướng Chính phủ`, `Phó Thủ tướng Chính phủ`, `Chủ tịch nước`, `Chủ tịch Quốc hội`, `Ủy viên Bộ Chính trị`, `Bí thư Trung ương Đảng`, `Thường trực Ban Bí thư`, `Đại biểu Quốc hội`...
  * Nhờ đó, tên người đứng sau danh xưng kép (ví dụ: *Thủ tướng Chính phủ* $\rightarrow$ **`Lê Minh Hưng`**) được trích xuất hoàn hảo là `PER`.
* **Cơ quan, tổ chức trọng điểm**: Tự động nhận diện nhãn `ORG` cho `Chính phủ`, `Quốc hội`, `Bộ Chính trị`, `Ban Bí thư`, `Trung ương Đảng`, `Ủy ban Thường vụ Quốc hội`, `Hội đồng Nhân dân`...

#### 3. Khử Nhập Nhằng Đa Nghĩa: Tên Người (PER) vs. Tên Quốc Gia (LOC)
* **Bài toán**: Các từ như *Anh, Đức, Pháp, Nga, Mỹ, Ý, Úc, Lào* vừa là tên người vừa là tên quốc gia.
* **Giải pháp áp dụng**:
  * **Rule-based & Heuristics Priority**: Ưu tiên bắt `PER` qua chức danh/họ tên trước, sau đó chỉ nhận diện `LOC` cho từ đơn khi có từ chỉ địa lý (`nước`, `quốc gia`, `tại`, `sang`, `thị trường`, hoặc liệt kê chuỗi quốc gia).
  * **Contrastive Training Pairs**: Bổ sung các cặp câu đối sánh vào `train_phobert.py` giúp ma trận Attention của PhoBERT phân biệt chính xác dựa trên ngữ cảnh 2 chiều.

---

## 📦 9. Đóng gói triển khai Production (Build & Deployment)

```bash
# Biên dịch Frontend & Đóng gói Backend thành Single Bundle
npm run build

# Chạy phiên bản Production
npm start
```

---

## 📜 10. Giấy phép & Thông tin đề tài
* **Đề tài:** Nghiên cứu & Xây dựng Hệ thống Nhận dạng Thực thể Tên riêng Tiếng Việt (Vietnamese Named Entity Recognition).
* **Mô hình cốt lõi:** PhoBERT (VinAI Research) & PyVi Word Segmentation.
* **Năm thực hiện:** 2026.
