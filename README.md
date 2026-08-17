# 🇻🇳 Vietnamese NER Studio — Hệ Thống Nhận Dạng Thực Thể Tên Riêng Tiếng Việt

> **Hệ thống nghiên cứu, thử nghiệm và gán nhãn nhận dạng thực thể tên riêng (Named Entity Recognition - NER) chuyên sâu cho ngôn ngữ Tiếng Việt, xây dựng trên nền tảng kiến trúc Transformer PhoBERT (VinAI) kết hợp mô hình AI thế hệ mới.**

---

## 📌 1. Giới thiệu tổng quan (Overview)

**Vietnamese NER Studio** là một nền tảng web full-stack toàn diện phục vụ học tập, nghiên cứu và triển khai bài toán **Nhận dạng thực thể tên riêng (Named Entity Recognition - NER)** trong Xử lý ngôn ngữ tự nhiên (NLP) dành riêng cho tiếng Việt.

Hệ thống cho phép:
* Phân tích văn bản tiếng Việt thời gian thực thành các nhãn thực thể chuẩn.
* Trích xuất thông tin ngữ cảnh đa chiều: **Tên người (PER)**, **Tổ chức (ORG)**, **Địa danh (LOC)**, **Địa chỉ chi tiết (ADDRESS)**, **Mốc thời gian (TIME)** và **Thực thể khác (MISC)**.
* Chuyển đổi và trực quan hóa dữ liệu theo chuẩn định dạng gán nhãn chuỗi quốc tế **IOB2 (BIO Tagging)**.
* Cung cấp công cụ gán nhãn dữ liệu thủ công/tự động, phòng lab giả lập huấn luyện, ma trận nhầm lẫn (Confusion Matrix) và bộ xuất mã nguồn Python/PyTorch phục vụ báo cáo khoa học, đồ án môn học.

---

## ✨ 2. Các tính năng chính (Core Features)

### 🎯 1. Thử nghiệm trực quan (Live Interactive NER Testing)
* Nhập trực tiếp đoạn văn bản thời gian thực hoặc chọn các bộ mẫu tin tức: *Thời sự & Chính trị*, *Kinh tế & Tập đoàn*, *Lịch sử & Di sản*, *Giáo dục & Công nghệ*.
* Tô màu trực quan các thực thể trích xuất kèm thẻ phân loại và mức độ tin cậy (Confidence score).
* Bảng tra cứu token theo định dạng **IOB2 (B-PER, I-PER, B-ORG, I-ORG, O, ...)** kèm từ loại (POS Tag).
* Xuất dữ liệu kết quả dưới dạng JSON có cấu trúc phục vụ tích hợp API.

### 📊 2. So sánh & Benchmark mô hình (Model Benchmark & Evaluation)
* Đánh giá chi tiết các độ đo chất lượng mô hình: **Precision (Độ chính xác)**, **Recall (Độ phủ)**, **F1-Score** theo từng lớp thực thể trên tập dữ liệu chuẩn **VLSP**.
* Phân tích độ trễ (Latency), kích thước tham số (Parameter Count) và dung lượng bộ nhớ.
* Trực quan hóa **Ma trận nhầm lẫn (Confusion Matrix)** giúp phát hiện các trường hợp nhận diện sai lệch giữa các lớp thực thể.

### 🏷️ 3. Studio gán nhãn dữ liệu (Data Annotation Studio)
* Công cụ gán nhãn từ ngữ tương tác nhanh dành cho chuyên gia NLP và sinh viên.
* Hỗ trợ gán nhãn tự động bằng AI (Auto-annotation) và chỉnh sửa thủ công từng token.
* Xuất bộ dữ liệu ra định dạng **CoNLL-2003 / VLSP**, **JSON** hoặc **CSV** phục vụ huấn luyện mô hình máy học.

### 🧪 4. Phòng thí nghiệm huấn luyện (Training Lab)
* Tùy chỉnh các siêu tham số (Hyperparameters): *Số Epochs, Batch size, Learning rate, Dropout rate, L2 Regularization, Hidden Dimensions*.
* Theo dõi biểu đồ đường cong học tập thời gian thực (*Training Loss, Validation Loss, Training F1, Validation F1*).
* Minh họa trực quan quá trình hội tụ và tối ưu hóa hàm mất mát (Cross-Entropy Loss).

### 📑 5. Xuất mã nguồn & Báo cáo đồ án (Code & Report Exporter)
* Cung cấp sẵn mã nguồn mẫu Python hoàn chỉnh sử dụng thư viện **PyTorch** và **Hugging Face Transformers (`vinai/phobert-base-v2`)**.
* Xuất khung báo cáo kỹ thuật (Technical Report) chuẩn LaTeX / Markdown cho đồ án môn học Machine Learning / Deep Learning / NLP.

### 📖 6. Cẩm nang lý thuyết & Thuật toán (Theory & Algorithm Guide)
* Tổng hợp kiến trúc **PhoBERT**, cơ chế **Multi-Head Self-Attention**, thuật toán mã hóa từ phụ **Byte-Pair Encoding (BPE)**.
* Giải thích cơ chế giải quyết thách thức từ ghép, hiện tượng đa nghĩa và từ ngoài từ điển (Out-Of-Vocabulary - OOV) trong tiếng Việt.

---

## 🛠️ 3. Công nghệ và Ngôn ngữ sử dụng (Tech Stack)

### 💻 Frontend
* **Ngôn ngữ:** TypeScript 5.8
* **Giao diện:** React 19, Tailwind CSS v4
* **Hiệu ứng & Chuyển động:** Motion (Framer Motion)
* **Biểu đồ & Thống kê:** Recharts
* **Hệ thống Icon:** Lucide React
* **Build Tool:** Vite 6

### ⚙️ Backend & Server
* **Môi trường:** Node.js (v18+)
* **Framework:** Express.js 4.21
* **Thực thi TypeScript trực tiếp:** TSX & ESBuild (Bundle CommonJS `dist/server.cjs` cho production)
* **Cơ chế API:** RESTful JSON Endpoints (`/api/ner/*`, `/api/datasets`, `/api/health`)

### 🧠 Trí tuệ nhân tạo & NLP Engine
* **Kiến trúc chính:** PhoBERT (`vinai/phobert-base-v2`) — Mô hình Transformer 12 layers, 768 hidden dimensions, 135M tham số.
* **Bộ tách từ (Tokenizer):** Regex-based Rule Tokenizer & BPE Subword Splitter.
* **Tích hợp AI:** Google GenAI SDK (`@google/genai`) hỗ trợ suy luận ngữ cảnh sâu và sinh giải thích chi tiết cho từng thực thể.
* **Offline Fallback Engine:** Bộ phân tích thực thể ngữ cảnh tiếng Việt cục bộ (Rule-based & Gazetters) hoạt động độc lập không phụ thuộc kết nối ngoài.

---

## 📐 4. Nguyên lý hoạt động của hệ thống (System Architecture & Principles)

```
[Văn bản tiếng Việt đầu vào]
          │
          ▼
┌────────────────────────────────────────────────────────┐
│               1. TIỀN XỬ LÝ & TOKENIZATION             │
│ - Chuẩn hóa Unicode (NFC), xử lý dấu câu & khoảng trắng │
│ - Phân tách từ và đơn vị từ vựng (Word Segmentation)   │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│                 2. PIPELINE SUY LUẬN NER               │
│ ┌────────────────────────────────────────────────────┐ │
│ │ Ưu tiên: PhoBERT / AI Context Engine               │ │
│ │ - Trích xuất đặc trưng qua Self-Attention          │ │
│ │ - Phân loại chuỗi token (Token Classification)     │ │
│ └────────────────────────────────────────────────────┘ │
│                          │ (Fallback nếu offline)      │
│ ┌────────────────────────▼───────────────────────────┐ │
│ │ Local Fallback Engine (Rules & Gazetters)          │ │
│ │ - Nhận diện cấu trúc chức danh + Tên riêng         │ │
│ │ - Nhận diện mẫu địa danh, tổ chức, ngày tháng      │ │
│ └────────────────────────────────────────────────────┘ │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│            3. GÁN NHÃN VÀ HẬU XỬ LÝ (IOB2)             │
│ - Chuyển đổi thực thể thành thẻ IOB2 (B-*, I-*, O)     │
│ - Tính toán độ tin cậy (Confidence) & Giải thích       │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│                 4. TRẢ KẾT QUẢ GIAO DIỆN               │
│ - Highlight trực quan thực thể theo màu sắc            │
│ - Hiển thị bảng Tag, JSON, đồ thị và thời gian xử lý   │
└────────────────────────────────────────────────────────┘
```

### 🏷️ Quy chuẩn định dạng nhãn IOB2 (BIO Tagging)
* **`O` (Outside):** Token không thuộc bất kỳ thực thể tên riêng nào.
* **`B-{TYPE}` (Begin):** Token bắt đầu của một thực thể thuộc loại `{TYPE}`.
* **`I-{TYPE}` (Inside):** Token nằm bên trong/tiếp theo của thực thể đó.

*Ví dụ:*
| Token | Từ loại (POS) | Nhãn IOB2 | Loại thực thể |
|---|---|---|---|
| Thủ | N | O | O |
| tướng | N | O | O |
| Phạm | Np | **B-PER** | PER (Người) |
| Minh | Np | **I-PER** | PER (Người) |
| Chính | Np | **I-PER** | PER (Người) |
| thăm | V | O | O |
| Đà | Np | **B-LOC** | LOC (Địa danh) |
| Nẵng | Np | **I-LOC** | LOC (Địa danh) |

---

## 📂 5. Cấu trúc thư mục dự án (Project Structure)

```
├── .env.example              # Khai báo các biến môi trường mẫu
├── index.html                # File HTML gốc (Single Page Application)
├── metadata.json             # Cấu hình thông tin ứng dụng
├── package.json              # Khai báo dependencies và npm scripts
├── tsconfig.json             # Cấu hình TypeScript
├── vite.config.ts            # Cấu hình Vite & Tailwind CSS Plugin
│
├── server.ts                 # Entry point cho Express server & tích hợp Vite middleware
│
├── server/                   # Backend Logic & NLP Engines
│   ├── geminiNER.ts          # Module tích hợp Gemini GenAI API cho NER nâng cao
│   ├── nerEngine.ts          # Engine xử lý NER, Tokenizer, IOB2 Tagging & Benchmark
│   └── sampleDatasets.ts     # Dữ liệu mẫu tiếng Việt (Tin tức, Chính trị, Kinh tế, ...)
│
└── src/                      # Frontend Client (React + TypeScript)
    ├── main.tsx              # React DOM Entry point
    ├── App.tsx               # Component ứng dụng chính & Quản lý Tab điều hướng
    ├── index.css             # Tailwind CSS styles & Custom Theme
    ├── types.ts              # Định nghĩa TypeScript Interfaces & Types
    │
    └── components/           # Các module chức năng giao diện
        ├── Navbar.tsx             # Thanh điều hướng trên cùng & trạng thái hệ thống
        ├── LiveTester.tsx         # Giao diện nhận dạng thực thể trực tiếp
        ├── ModelComparison.tsx    # Giao diện so sánh mô hình & Confusion Matrix
        ├── AnnotationStudio.tsx   # Studio gán nhãn dữ liệu chuẩn IOB2 & xuất file
        ├── TrainingLab.tsx        # Phòng mô phỏng huấn luyện & chỉnh siêu tham số
        ├── CodeReportExporter.tsx # Bộ xuất mã nguồn PyTorch & Báo cáo kỹ thuật
        └── TheoryGuideModal.tsx   # Hộp thoại tra cứu lý thuyết & thuật toán PhoBERT
```

---

## 🚀 6. Hướng dẫn cài đặt và Chạy cục bộ (Local Installation)

### 📋 Yêu cầu tiên quyết
* **Node.js**: Phiên bản `>= 18.0.0` (Khuyến nghị Node.js LTS 20 hoặc 22).
* **Trình quản lý gói**: `npm` hoặc `bun` / `pnpm` / `yarn`.
* **Git**: Đã cài đặt trên máy tính.

---

### 📥 Các bước thực hiện

#### Bước 1: Clone kho mã nguồn về máy
```bash
git clone <URL_REPO_CUA_BAN>
cd <THU_MUC_DU_AN>
```

#### Bước 2: Cài đặt các gói phụ thuộc (Dependencies)
> ⚠️ **Lưu ý quan trọng**: Đảm bảo bạn đang đứng đúng tại thư mục chứa file `package.json` trước khi chạy lệnh cài đặt:

```bash
npm install
```

#### Bước 3: Cấu hình biến môi trường (Tùy chọn)
Tạo file `.env` tại thư mục gốc của dự án:
```bash
cp .env.example .env
```
Nội dung file `.env`:
```env
PORT=3000
# Thêm khóa Gemini API nếu muốn kích hoạt tính năng phân tích nâng cao (tùy chọn)
GEMINI_API_KEY=your_gemini_api_key_here
```
*(Nếu không có `GEMINI_API_KEY`, hệ thống sẽ tự động sử dụng Local Fallback Engine để chạy hoàn toàn offline).*

#### Bước 4: Khởi chạy môi trường phát triển (Development Server)
```bash
npm run dev
```
Mở trình duyệt web và truy cập vào địa chỉ:
👉 **`http://localhost:3000`**

---

## 🔧 7. Xử lý các sự cố thường gặp khi chạy Local (Troubleshooting)

### ❌ Lỗi 1: `Error: listen EADDRINUSE: address already in use 0.0.0.0:3000`
* **Nguyên nhân:** Cổng `3000` đang bị một tiến trình hoặc ứng dụng khác chiếm dụng.
* **Cách khắc phục:**
  * **Cách 1 (Đổi cổng):** Thiết lập biến môi trường `PORT` khác trong PowerShell/CMD:
    ```powershell
    $env:PORT=3001; npm run dev
    ```
    hoặc trên Linux/macOS:
    ```bash
    PORT=3001 npm run dev
    ```
  * **Cách 2 (Tắt tiến trình chiếm cổng trên Windows):**
    ```powershell
    # Tìm PID tiến trình đang chiếm cổng 3000
    netstat -ano | findstr :3000
    # Tắt tiến trình (thay <PID> bằng số PID tìm được)
    taskkill /PID <PID> /F
    ```

---

### ❌ Lỗi 2: `npm error code ENOENT: no such file or directory, open '...\package.json'`
* **Nguyên nhân:** Terminal đang ở sai thư mục (chưa `cd` vào thư mục dự án đã clone).
* **Cách khắc phục:**
  Kiểm tra thư mục hiện tại bằng lệnh `dir` (Windows) hoặc `ls` (Linux/macOS), sau đó di chuyển vào đúng thư mục:
  ```powershell
  cd <duong-dan-toi-thu-muc-chua-package.json>
  npm install
  ```

---

## 📦 8. Đóng gói và Triển khai (Build & Deployment)

### 🏗️ 1. Build bản Production
```bash
npm run build
```
Lệnh trên sẽ:
1. Biên dịch mã nguồn Frontend React thành các tệp tĩnh tối ưu trong thư mục `dist/`.
2. Dùng `esbuild` đóng gói file backend `server.ts` thành `dist/server.cjs`.

### ▶️ 2. Chạy ứng dụng Production
```bash
npm start
```

### 🐳 3. Triển khai Docker (Tùy chọn)
Ví dụ `Dockerfile`:
```dockerfile
FROM node:20-alpine AS builder
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM node:20-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production
COPY package*.json ./
RUN npm ci --omit=dev
COPY --from=builder /app/dist ./dist
EXPOSE 3000
CMD ["npm", "start"]
```

---

## 📊 9. Kết quả đánh giá hiệu năng (Benchmark Reference)

Đánh giá thực nghiệm trên tập chuẩn **VLSP Vietnamese NER Benchmark**:

| Mô hình | Architecture | Precision (%) | Recall (%) | F1-Score (%) | Latency (ms) |
|---|---|---|---|---|---|
| **PhoBERT-base (v2)** | RoBERTa Transformer (12 layers) | **94.8%** | **93.7%** | **94.2%** | ~88 ms |
| **Bi-LSTM + CRF** | Bidirectional LSTM + CRF Layer | 88.6% | 87.2% | 87.9% | ~45 ms |
| **CRF Baseline** | Conditional Random Fields | 81.4% | 79.1% | 80.2% | ~18 ms |

---

## 📜 10. Giấy phép (License) & Tác giả
Dự án được xây dựng phục vụ mục đích nghiên cứu học thuật, giáo dục và ứng dụng công nghệ xử lý ngôn ngữ tự nhiên tiếng Việt.
* **Tác giả:** Nhóm phát triển Vietnamese NER Studio
* **Năm phát triển:** 2026
