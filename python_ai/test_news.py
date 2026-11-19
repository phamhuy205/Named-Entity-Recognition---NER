# -*- coding: utf-8 -*-
"""Test NER với văn bản thực tế từ báo chí Việt Nam"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')
from custom_hybrid_model import CustomVietnameseNER

ner = CustomVietnameseNER()

# Test với nhiều loại văn bản thực tế
test_texts = [
    # Nghị định / văn bản pháp luật
    'Ngày 15/8/2026, Thủ tướng Chính phủ Phạm Minh Chính ký Nghị định số 123/2026/NĐ-CP về quản lý thuế. '
    'Bộ Tài chính Hồ Đức Phớc cho biết, nghị định có hiệu lực từ ngày 01/10/2026.',
    
    # Tin tức thời sự
    'Chủ tịch nước Võ Văn Thưởng tiếp Đại sứ Nhật Bản tại Phủ Chủ tịch, Hà Nội. '
    'Hai bên thảo luận về hợp tác đầu tư trong lĩnh vực công nghệ cao.',
    
    # Tin giáo dục
    'GS.TS Nguyễn Thanh Long, Bộ trưởng Bộ Y tế, đề xuất tăng cường đào tạo bác sĩ tại các bệnh viện tuyến huyện. '
    'Trường Đại học Y Hà Nội sẽ tuyển sinh 2.000 chỉ tiêu cho năm học 2026-2027.',
    
    # Tin địa phương
    'UBND thành phố Đà Nẵng vừa ban hành Quyết định về quy hoạch khu đô thị mới. '
    'Phường Hải Châu I, quận Hải Châu, thành phố Đà Nẵng được lựa chọn làm khu thí điểm.',
    
    # Tin doanh nghiệp
    'Tập đoàn Vingroup (VIC) công bố doanh thu quý III/2026 đạt 35.000 tỷ đồng. '
    'Tổng giám đốc Nguyễn Việt Quang cho biết, VinFast sẽ mở rộng nhà máy tại Hải Phòng.',
    
    # Nghị định về giáo dục
    'Theo Nghị định 86/2021/NĐ-CP của Chính phủ, Trường Đại học Bách khoa Hà Nội được quyền tự chủ '
    'trong tuyển sinh và đào tạo. PGS.TS Nguyễn Ngọc Hiếu, Hiệu trưởng nhà trường, cho biết sẽ '
    'tuyển sinh 6.500 chỉ tiêu.',
    
    # Văn bản hành chính
    'Ngày 20/9/2026, Sở Giáo dục và Đào tạo TP.HCM ban hành Công văn số 1234/SGD-ĐT về việc '
    'tổ chức kỳ thi tốt nghiệp THPT. Phòng Giáo dục quận 1, TP.HCM sẽ phối hợp tổ chức.',
    
    # Tin quốc tế
    'Tổng thống Mỹ Joe Biden gặp Thủ tướng Nhật Bản Kishida Fumio tại Washington. '
    'Hai nhà lãnh đạo thảo luận về vấn đề Biển Đông và hợp tác quốc phòng.',
]

print("=" * 80)
print("TEST NHẬN DIỆN THỰC THỂ TIẾNG VIỆT - CUSTOM HYBRID NER v2.0")
print("=" * 80)

total_entities = 0
for i, text in enumerate(test_texts, 1):
    entities = ner.extract_entities(text)
    total_entities += len(entities)
    
    print(f"\n{'='*80}")
    print(f"TEST {i}:")
    print(f"{'='*80}")
    print(f"Văn bản: {text}")
    print(f"\nKết quả nhận diện ({len(entities)} thực thể):")
    print("-" * 80)
    
    for e in sorted(entities, key=lambda x: x['start']):
        # Highlight text trong câu
        highlighted = text[:e['start']] + f"【{e['text']}】" + text[e['end']:]
        print(f"  [{e['type']:4s}] \"{e['text']}\"")
        print(f"        Vị trí: {e['start']}-{e['end']}, Nguồn: {e['source']}")
        print()

print("\n" + "=" * 80)
print(f"TỔNG KẾT: {total_entities} thực thể được nhận diện từ {len(test_texts)} văn bản")
print("=" * 80)
