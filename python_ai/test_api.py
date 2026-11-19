# -*- coding: utf-8 -*-
"""Test predict_entities qua API"""
import sys
sys.path.insert(0, '.')
import ner_common as nc
from model_registry import predict_entities

text = "Phối hợp tham gia Ngày hội đổi mới sáng tạo quốc gia và Ngày Chuyển đổi số quốc gia năm 2026 trên địa bàn Phường Mạo Khê"

print(f"Text length: {len(text)}")
print(f"Text: {text}")
print()

entities, info = predict_entities("custom_hybrid", text)

print(f"\nFound {len(entities)} entities:")
for e in entities:
    # Extract the actual text from offsets
    actual = text[e['start']:e['end']]
    print(f"  [{e['type']:4s}] start={e['start']:3d} end={e['end']:3d}")
    print(f"         entity['text'] = '{e['text']}'")
    print(f"         actual text     = '{actual}'")
    if e['text'] != actual:
        print(f"         *** MISMATCH ***")
    print()
