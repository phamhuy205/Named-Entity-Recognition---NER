# -*- coding: utf-8 -*-
"""Test với text đầy đủ từ screenshot"""
import sys
sys.path.insert(0, '.')
from model_registry import predict_entities

# Text đầy đủ từ screenshot (có \n như trong document)
text = """Phối hợp tham gia Ngày hội đổi mới sáng tạo quốc gia và
Ngày Chuyển đổi số quốc gia năm 2026 trên địa bàn Phường Mạo Khê

Căn cứ Quyết định số 505/QD-TTg ngày 22/4/2026 của Thủ tướng Chính phủ về Ngày Chuyển đổi số quốc gia;

Căn cứ Quyết định số 3726/QD-BKHC ngày 09/9/2026 của Bộ trưởng Bộ Khoa học và Công nghệ phê duyệt Kế hoạch triển khai Quyết định số 505/QD-TTg ngày 22/4/2026 của Thủ tướng Chính phủ về Ngày Chuyển đổi số quốc gia năm 2026;

Căn cứ Kế hoạch số .../KH-UBND ngày 29/9/2026 của UBND phường Mạo Khê về tổ chức các hoạt động hưởng ứng Ngày hội đổi mới sáng tạo quốc gia và Ngày Chuyển đổi số quốc gia năm 2026 trên địa bàn phường Mạo Khê;"""

entities, info = predict_entities("custom_hybrid", text)

print(f"Text length: {len(text)}")
print(f"Found {len(entities)} entities\n")

# Sort by start
sorted_ents = sorted(entities, key=lambda e: e['start'])

# Check overlaps and text mismatch
for i, e in enumerate(sorted_ents):
    actual = text[e['start']:e['end']] if e['end'] <= len(text) else 'OUT OF RANGE'
    match = "✓" if e['text'] == actual else f"✗ expected='{actual}'"
    
    # Check overlap
    overlap = ""
    if i + 1 < len(sorted_ents):
        next_e = sorted_ents[i + 1]
        if e['end'] > next_e['start']:
            overlap_text = text[next_e['start']:min(e['end'], next_e['end'])]
            overlap = f" *** OVERLAP: '{overlap_text}' ***"
    
    print(f"[{i:2d}] [{e['type']:4s}] ({e['start']:3d},{e['end']:3d}) '{e['text']}' {match}{overlap}")
