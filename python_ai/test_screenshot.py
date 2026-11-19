# -*- coding: utf-8 -*-
"""Test với văn bản từ screenshot"""
import sys
sys.path.insert(0, '.')
import ner_common as nc
from model_registry import predict_entities

# Văn bản từ screenshot
text = """Căn cứ Quyết định số 505/QĐ-TTg ngày 22/4/2026 của Thủ tướng Chính phủ về Ngày Chuyển đổi số quốc gia;

Căn cứ Quyết định số 3726/QD-BKHC ngày 09/9/2026 của Bộ trưởng Bộ Khoa học và Công nghệ phê duyệt Kế hoạch triển khai Quyết định số 505/QD-TTg ngày 22/4/2026 của Thủ tướng Chính phủ về Ngày Chuyển đổi số quốc gia năm 2026;

Căn cứ Kế hoạch số .../KH-UBND ngày 29/9/2026 của UBND phường Mạo Khê về tổ chức các hoạt động hưởng ứng Ngày hội đổi mới sáng tạo quốc gia và Ngày Chuyển đổi số quốc gia năm 2026 trên địa bàn phường Mạo Khê;"""

entities, info = predict_entities("custom_hybrid", text)

print(f"Text length: {len(text)}")
print(f"Found {len(entities)} entities:\n")

for e in entities:
    actual = text[e['start']:e['end']]
    status = "✓" if e['text'] == actual else "✗ MISMATCH"
    print(f"[{e['type']:4s}] {status}")
    print(f"  entity['text'] = '{e['text']}'")
    if e['text'] != actual:
        print(f"  actual text    = '{actual}'")
    print(f"  start={e['start']}, end={e['end']}, source={e.get('source', '?')}")
    print()
