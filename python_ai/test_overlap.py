# -*- coding: utf-8 -*-
"""Test cho overlapping entities"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')
from model_registry import predict_entities

text = """Căn cứ Kế hoạch số .../KH-UBND ngày 29/9/2026 của UBND phường Mạo Khê về tổ chức các hoạt động hưởng ứng Ngày hội đổi mới sáng tạo quốc gia và Ngày Chuyển đổi số quốc gia năm 2026 trên địa bàn phường Mạo Khê;"""

entities, info = predict_entities("custom_hybrid", text)

print(f"Found {len(entities)} entities:\n")

# Check for overlaps
sorted_ents = sorted(entities, key=lambda e: e['start'])
for i, e in enumerate(sorted_ents):
    actual = text[e['start']:e['end']]
    print(f"[{i:2d}] [{e['type']:4s}] start={e['start']:3d} end={e['end']:3d} '{e['text']}'")
    
    # Check overlap with next entity
    if i + 1 < len(sorted_ents):
        next_e = sorted_ents[i + 1]
        if e['end'] > next_e['start']:
            overlap_start = next_e['start']
            overlap_end = min(e['end'], next_e['end'])
            overlap_text = text[overlap_start:overlap_end]
            print(f"     *** OVERLAP with next: '{overlap_text}' ***")

# Check for text mismatch
print("\n--- Text mismatch check ---")
for e in entities:
    actual = text[e['start']:e['end']]
    if e['text'] != actual:
        print(f"MISMATCH: entity='{e['text']}', actual='{actual}', start={e['start']}, end={e['end']}")
