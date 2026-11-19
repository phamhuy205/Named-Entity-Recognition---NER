# -*- coding: utf-8 -*-
"""Debug text alignment issue"""
import sys
sys.path.insert(0, '.')
import ner_common as nc

# Test text from screenshot
text = "Phối hợp tham gia Ngày hội đổi mới sáng tạo quốc gia và Ngày Chuyển đổi số quốc gia năm 2026 trên địa bàn Phường Mạo Khê"

# Segment words
words = nc.segment_words(text)
print(f"Text: {text}")
print(f"\nSegmented words ({len(words)}):")
for i, w in enumerate(words):
    print(f"  [{i}] {w}")

# Align to text
offsets = nc.align_tokens_to_text(text, words)
print(f"\nOffsets:")
for i, ((start, end), word) in enumerate(zip(offsets, words)):
    surface = text[start:end] if end > start else "NOT FOUND"
    print(f"  [{i}] {word} -> ({start}, {end}) = '{surface}'")
    if word.replace("_", " ").lower() != surface.lower() and surface != "NOT FOUND":
        print(f"       MISMATCH: expected '{word.replace('_', ' ')}'")
