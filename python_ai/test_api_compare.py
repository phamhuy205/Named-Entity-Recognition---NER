# -*- coding: utf-8 -*-
"""Test xem Python có modify text không"""
import sys
sys.path.insert(0, '.')
import json
import urllib.request

text = """Căn cứ Quyết định số 505/QD-TTg ngày 22/4/2026 của Thủ tướng Chính phủ về Ngày Chuyển đổi số quốc gia;

Căn cứ Quyết định số 3726/QD-BKHC ngày 09/9/2026 của Bộ trưởng Bộ Khoa học và Công nghệ phê duyệt."""

# Send to API
data = json.dumps({"text": text, "modelType": "custom_hybrid"}).encode('utf-8')
req = urllib.request.Request(
    'http://127.0.0.1:8000/predict',
    data=data,
    headers={'Content-Type': 'application/json'}
)

try:
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read().decode('utf-8'))
        
        print(f"Input text length: {len(text)}")
        print(f"Response text length: {len(result['text'])}")
        print(f"Text match: {text == result['text']}")
        
        if text != result['text']:
            print(f"\nFirst difference:")
            for i, (c1, c2) in enumerate(zip(text, result['text'])):
                if c1 != c2:
                    print(f"  Position {i}: input='{repr(c1)}', response='{repr(c2)}'")
                    print(f"  Context: ...{text[max(0,i-10):i+10]}...")
                    print(f"           ...{result['text'][max(0,i-10):i+10]}...")
                    break
        
        print(f"\nEntities ({len(result['entities'])}):")
        for e in result['entities']:
            actual_input = text[e['start']:e['end']] if e['end'] <= len(text) else 'OUT OF RANGE'
            actual_resp = result['text'][e['start']:e['end']] if e['end'] <= len(result['text']) else 'OUT OF RANGE'
            match_input = "✓" if e['text'] == actual_input else "✗"
            match_resp = "✓" if e['text'] == actual_resp else "✗"
            print(f"  [{e['type']:4s}] '{e['text']}'")
            print(f"         vs input: {match_input} '{actual_input}'")
            print(f"         vs resp:  {match_resp} '{actual_resp}'")
            
except Exception as e:
    print(f"Error: {e}")
    print("Make sure Python server is running on port 8000")
