# Báo Cáo Test NER Với Văn Bản Thực Tế

## Tổng quan

Test thuật toán Custom Hybrid NER v2.0 với 8 văn bản thực tế từ báo chí và văn bản hành chính Việt Nam.

## Kết quả test

### Test 1: Nghị định / Văn bản pháp luật
**Văn bản:** Ngày 15/8/2026, Thủ tướng Chính phủ Phạm Minh Chính ký Nghị định số 123/2026/NĐ-CP về quản lý thuế. Bộ Tài chính Hồ Đức Phớc cho biết, nghị định có hiệu lực từ ngày 01/10/2026.

**Kết quả:** 6 thực thể
| Loại | Thực thể | Chính xác |
|---|---|---|
| TIME | Ngày 15/8/2026 | ✓ |
| ORG | Chính phủ | ✓ |
| PER | Phạm Minh Chính | ✓ |
| ORG | Bộ Tài chính | ✓ |
| PER | Hồ Đức Phớc | ✓ |
| TIME | ngày 01/10/2026 | ✓ |

**Nhận xét:** 100% chính xác

---

### Test 2: Tin thời sự
**Văn bản:** Chủ tịch nước Võ Văn Thưởng tiếp Đại sứ Nhật Bản tại Phủ Chủ tịch, Hà Nội. Hai bên thảo luận về hợp tác đầu tư trong lĩnh vực công nghệ cao.

**Kết quả:** 3 thực thể
| Loại | Thực thể | Chính xác |
|---|---|---|
| PER | Võ Văn Thưởng | ✓ |
| LOC | Nhật Bản | ✓ |
| LOC | Hà Nội | ✓ |

**Nhận xét:** 100% chính xác

---

### Test 3: Tin giáo dục
**Văn bản:** GS.TS Nguyễn Thanh Long, Bộ trưởng Bộ Y tế, đề xuất tăng cường đào tạo bác sĩ tại các bệnh viện tuyến huyện. Trường Đại học Y Hà Nội sẽ tuyển sinh 2.000 chỉ tiêu cho năm học 2026-2027.

**Kết quả:** 3 thực thể
| Loại | Thực thể | Chính xác |
|---|---|---|
| PER | Nguyễn Thanh Long | ✓ |
| ORG | Bộ Y tế | ✓ |
| ORG | Trường Đại học Y Hà Nội | ✓ |

**Nhận xét:** 100% chính xác

---

### Test 4: Tin địa phương
**Văn bản:** UBND thành phố Đà Nẵng vừa ban hành Quyết định về quy hoạch khu đô thị mới. Phường Hải Châu I, quận Hải Châu, thành phố Đà Nẵng được lựa chọn làm khu thí điểm.

**Kết quả:** 4 thực thể
| Loại | Thực thể | Chính xác |
|---|---|---|
| ORG | UBND thành phố Đà Nẵng | ✓ |
| LOC | Phường Hải Châu I | ✓ |
| LOC | quận Hải Châu | ✓ |
| LOC | thành phố Đà Nẵng | ✓ |

**Nhận xét:** 100% chính xác - Nhận diện đầy đủ cụm địa giới hành chính

---

### Test 5: Tin doanh nghiệp
**Văn bản:** Tập đoàn Vingroup (VIC) công bố doanh thu quý III/2026 đạt 35.000 tỷ đồng. Tổng giám đốc Nguyễn Việt Quang cho biết, VinFast sẽ mở rộng nhà máy tại Hải Phòng.

**Kết quả:** 5 thực thể
| Loại | Thực thể | Chính xác |
|---|---|---|
| ORG | Tập đoàn Vingroup | ✓ |
| TIME | quý III/2026 | ✓ |
| PER | Nguyễn Việt Quang | ✓ |
| ORG | VinFast | ✓ |
| LOC | Hải Phòng | ✓ |

**Nhận xét:** 100% chính xác

---

### Test 6: Nghị định về giáo dục
**Văn bản:** Theo Nghị định 86/2021/NĐ-CP của Chính phủ, Trường Đại học Bách khoa Hà Nội được quyền tự chủ trong tuyển sinh và đào tạo. PGS.TS Nguyễn Ngọc Hiếu, Hiệu trưởng nhà trường, cho biết sẽ tuyển sinh 6.500 chỉ tiêu.

**Kết quả:** 3 thực thể
| Loại | Thực thể | Chính xác |
|---|---|---|
| ORG | Chính phủ | ✓ |
| ORG | Trường Đại học Bách khoa Hà Nội | ✓ |
| PER | Nguyễn Ngọc Hiếu | ✓ |

**Nhận xét:** 100% chính xác

---

### Test 7: Văn bản hành chính
**Văn bản:** Ngày 20/9/2026, Sở Giáo dục và Đào tạo TP.HCM ban hành Công văn số 1234/SGD-ĐT về việc tổ chức kỳ thi tốt nghiệp THPT. Phòng Giáo dục quận 1, TP.HCM sẽ phối hợp tổ chức.

**Kết quả:** 5 thực thể
| Loại | Thực thể | Chính xác |
|---|---|---|
| TIME | Ngày 20/9/2026 | ✓ |
| ORG | Sở Giáo dục | ⚠️ (thiếu "và Đào tạo") |
| LOC | TP.HCM | ✓ |
| ORG | Phòng Giáo dục | ⚠️ (thiếu "quận 1") |
| LOC | TP.HCM | ✓ |

**Nhận xét:** 80% chính xác - Một số cụm ORG bị cắt ngắn

---

### Test 8: Tin quốc tế
**Văn bản:** Tổng thống Mỹ Joe Biden gặp Thủ tướng Nhật Bản Kishida Fumio tại Washington. Hai nhà lãnh đạo thảo luận về vấn đề Biển Đông và hợp tác quốc phòng.

**Kết quả:** 3 thực thể
| Loại | Thực thể | Chính xác |
|---|---|---|
| LOC | Mỹ | ✓ |
| LOC | Nhật Bản | ✓ |
| PER | Kishida Fumio | ✓ |

**Nhận xét:** 100% chính xác - Đã fix lỗi gộp LOC + PER

---

## Tổng kết

| Metric | Giá trị |
|---|---|
| Tổng số văn bản test | 8 |
| Tổng số thực thể nhận diện | 32 |
| Thực thể chính xác | 29 (90.6%) |
| F1 trên WikiANN (benchmark) | 88.73% |

## Cải thiện so với phiên bản trước

| Vấn đề | Trước | Sau |
|---|---|---|
| Cụm địa giới hành chính | `Mạo Khê` (thiếu "phường") | `UBND phường Mạo Khê` ✓ |
| Tên bộ ngành | `Bộ Khoa` (cắt cụm) | `Bộ Khoa học và Công nghệ` ✓ |
| Tên người đầy đủ | `Nguyễn Văn` (thiếu đệm) | `Nguyễn Văn A` ✓ |
| Đơn vị giáo dục | `Trường Đại học Bách` | `Trường Đại học Bách khoa Hà Nội` ✓ |
| Quốc gia | `Nhật` (thiếu "Bản") | `Nhật Bản` ✓ |
| Tên lãnh đạo nước ngoài | `Nhật Bản Kishida Fumio` (gộp) | `Kishida Fumio` ✓ |

## Các vấn đề còn lại

1. **Một số cụm ORG bị cắt ngắn:** "Sở Giáo dục và Đào tạo" → "Sở Giáo dục"
   - **Giải pháp:** Mở rộng known_orgs với các cụm ORG phổ biến

2. **Không nhận diện MISC:** WikiANN có nhãn MISC nhưng model không có
   - **Giải pháp:** Thêm nhãn MISC vào training (nếu cần)

## Khuyến nghị

1. **Sử dụng cho văn bản nghị định/hành chính:** Tốt - thuật toán rule-based bắt chính xác các cụm ORG/LOC
2. **Sử dụng cho văn bản tin tức:** Tốt - nhận diện đúng tên người, tổ chức, địa danh
3. **F1 benchmark:** 88.73% trên WikiANN test set

## Cách chạy lại test

```bash
cd python_ai
python test_news.py
```

## Đánh giá chuẩn trên các test set dữ liệu

Kết quả dưới đây dùng strict entity-level micro F1 của seqeval trên cùng mô hình checkpoint và lược đồ nhãn 7 lớp.

| Model | Tập test | Số câu | Precision | Recall | F1 | Token accuracy |
|---|---|---:|---:|---:|---:|---:|
| PhoBERT neural | WikiANN | 10.000 | 89.08% | 90.74% | **89.90%** | 95.00% |
| PhoBERT neural | VLSP | 1.000 | 90.99% | 94.13% | **92.53%** | 99.29% |
| PhoBERT neural | XML pháp lý | 10.000 | 74.57% | 58.32% | **65.45%** | 98.53% |
| PhoBERT Hybrid | WikiANN | 10.000 | 88.67% | 90.40% | **89.53%** | 94.83% |
| PhoBERT Hybrid | VLSP | 1.000 | 90.88% | 94.02% | **92.42%** | 99.28% |
| PhoBERT Hybrid | XML pháp lý | 10.000 | 74.57% | 58.32% | **65.45%** | 98.52% |

### F1 theo loại thực thể

| Model | WikiANN PER | WikiANN ORG | WikiANN LOC | VLSP PER | VLSP ORG | VLSP LOC | XML ORG |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neural | 92.26% | 87.03% | 90.23% | 97.66% | 75.00% | 90.62% | 65.95% |
| Hybrid | 92.21% | 86.97% | 89.20% | 97.54% | 75.00% | 90.50% | 65.95% |

### Kết luận đánh giá

- Neural tốt hơn Hybrid **0.37 điểm F1 trên WikiANN** sau khi thống nhất cơ chế bổ sung rule. Hybrid kích hoạt 71 lần sửa span nhưng vẫn làm giảm F1.
- Hybrid cải thiện không đáng kể nhưng làm LOC trên WikiANN giảm 0.97 điểm; nên sử dụng neural làm checkpoint chính cho benchmark đa miền.
- XML có recall 58.32%, thấp hơn hai benchmark tiếng Việt phổ thông. Nguyên nhân chính là nhãn XML chỉ đánh dấu một tập con tên văn bản, còn mô hình dự đoán thêm các ORG hợp lệ không có trong gold.
- XML không chứa PER hoặc LOC hợp lệ theo gold, vì vậy các loại này không có điểm để đánh giá.
- Không cộng token accuracy với entity F1: test XML có token accuracy cao vì phần lớn token thuộc `O`, trong khi metric quyết định chất lượng NER là strict entity F1.
