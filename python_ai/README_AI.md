# 🐍 Hướng dẫn Chạy Python AI Core (Custom Hybrid PhoBERT)

Thư mục này chứa **Lõi trí tuệ nhân tạo (AI Core)** của dự án, được viết hoàn toàn bằng **Python** và **PyTorch** phục vụ bài toán Nhận dạng thực thể tiếng Việt (PhoBERT NER).

---

## 📦 Cài đặt thư viện Python

```bash
cd python_ai
pip install -r requirements.txt
```

---

## 🏃 1. Khởi động AI Microservice (FastAPI Server)

Chạy lệnh:
```bash
python inference_server.py
```
* **Endpoint Swagger Docs:** `http://127.0.0.1:8000/docs`
* **Health check:** `http://127.0.0.1:8000/health`
* **Dự đoán thực thể:** `POST http://127.0.0.1:8000/predict` với Body JSON:
  ```json
  {
    "text": "Thủ tướng Phạm Minh Chính thăm thành phố Đà Nẵng và làm việc với Tập đoàn Viettel vào ngày 15/08/2026."
  }
  ```

Hệ thống Node.js/TypeScript Frontend sẽ tự động phát hiện và kết nối với Python Service này ở cổng `8000`.

---

## 📥 2. Tải các Bộ Dữ Liệu Gán Nhãn Tiếng Việt (Datasets)

Để tải sẵn 40,000 câu gán nhãn tiếng Việt chuẩn IOB2 (`PER`, `ORG`, `LOC`) từ WikiANN Vietnamese:
```bash
python download_datasets.py --download-wikiann
```
Các tệp dữ liệu huấn luyện CoNLL sẽ được lưu tự động tại `python_ai/data/`:
* `wikiann_vi_train.conll` (20,000 câu)
* `wikiann_vi_validation.conll` (10,000 câu)
* `wikiann_vi_test.conll` (10,000 câu)

Các nguồn dữ liệu chất lượng cao khác:
* **PhoNER_COVID19 (VinAI Research)**: 10 nhãn thực thể chuyên sâu (GitHub: `VinAIResearch/PhoNER_COVID19` hoặc Hugging Face `datnguyen/phoner_covid19`).
* **VLSP 2016 / 2018 NER**: Bộ benchmark chuẩn mực quốc gia (tải tại `vlsp.org.vn`).
* **Studio Gán Nhãn**: Tự gán nhãn và xuất tệp CoNLL tại tab "Studio Gán Nhãn" trên giao diện Web.

---

## 🧠 3. Huấn luyện mô hình PhoBERT mới (Training)

Tải WikiANN tiếng Việt từ Hugging Face và chuyển sang CoNLL/IOB2:
```bash
python download_wikiann.py
```
Lệnh tạo `data/wikiann_vi/train.conll`, `validation.conll` và `test.conll`.

Đặt dữ liệu VLSP vào `data/vlsp/train.json` và `data/vlsp/valid.json`. Script sẽ chuẩn hóa cả hai nguồn về 7 nhãn IOB2: `O`, `B/I-PER`, `B/I-LOC`, `B/I-ORG`; các nhãn khác của VLSP được chuyển thành `O`.

Chạy script huấn luyện checkpoint cho mô hình riêng với PyTorch & Hugging Face:
```bash
python train_phobert.py 10 --wikiann-dir data/wikiann_vi --vlsp-dir data/vlsp --output-dir ./saved_custom_hybrid_ner
```
Lệnh này chỉ huấn luyện **Custom Hybrid**: PhoBERT là backbone học từ WikiANN + VLSP, sau đó `custom_model_inference.py` ghép thêm tầng luật chuyên gia. Bi-LSTM-CRF và CRF không được train bởi lệnh này; chúng chỉ là mô hình gợi ý để so sánh trên giao diện. Nếu một nguồn thiếu, nguồn còn lại vẫn được dùng. Nếu cả hai thiếu, script giữ fallback dữ liệu mẫu. Số `10` là số epoch và mô hình tốt nhất được lưu tại `./saved_custom_hybrid_ner`.

Có thể chỉ định thư mục dữ liệu khác:
```bash
python train_phobert.py 3 --wikiann-dir data/wikiann_vi --vlsp-dir data/vlsp --batch-size 16 --output-dir ./saved_custom_hybrid_ner
```

Sau khi train xong, giữ thư mục `saved_custom_hybrid_ner` ở cạnh `inference_server.py` rồi khởi động lại Python service. Khi chọn `custom_hybrid`, service sẽ dùng checkpoint này và ghép thêm tầng luật chuyên gia. Có thể đặt checkpoint ở vị trí khác bằng biến môi trường `CUSTOM_MODEL_DIR`.

---

## ⚡ 4. Xuất sang ONNX & Lượng tử hóa INT8 (Inference < 15ms)

Để mô hình chạy siêu tốc trên CPU mà không cần GPU:
```bash
python export_onnx.py
```
Script sẽ sinh ra tệp `phobert_ner_quantized.onnx` với dung lượng chỉ ~135MB (giảm 4 lần so với bản gốc 540MB) và tốc độ suy luận dưới 15ms.

---

## 💡 5. Các cơ chế xử lý nâng cao đã tích hợp trong Python Core
1. **Khử nhập nhằng đa nghĩa Tên người (PER) vs. Tên quốc gia (LOC)**:
   - Các từ đơn: `Anh`, `Đức`, `Pháp`, `Nga`, `Mỹ`, `Ý`, `Úc`, `Lào`... được phân biệt tự động dựa trên Attention 2 chiều và tiền tố ngữ cảnh (chức danh, cấu trúc họ tiếng Việt vs. từ chỉ địa lý chính trị).
2. **Trích xuất Mốc thời gian linh hoạt (TIME)**:
   - Hỗ trợ ngày rút gọn (`18/8`, `Chiều 18/8`), cụm tháng/năm (`tháng 8/2026`, `tháng 8-2026`), mốc kỳ họp (`Kỳ họp thứ 2`, `Phiên họp thứ 5`).
3. **Mở rộng danh mục Tổ chức và Chức danh**:
   - Nhận diện các chức danh cấp cao (`Thủ tướng Chính phủ`, `Chủ tịch nước`, `Chủ tịch Quốc hội`, `Ủy viên Bộ Chính trị`...) và cơ quan nhà nước (`Chính phủ`, `Quốc hội`, `Bộ Chính trị`, `Ban Bí thư`, `Trung ương Đảng`...).
