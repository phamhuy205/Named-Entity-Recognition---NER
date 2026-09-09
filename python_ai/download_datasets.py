"""
Script tải và chuẩn bị các tập dữ liệu NER tiếng Việt có gán nhãn sẵn
(Vietnamese Named Entity Recognition Datasets Downloader & Preprocessor)

Hỗ trợ các nguồn dữ liệu chuẩn:
1. WikiANN Vietnamese (PAN-X vi) qua Hugging Face Datasets (PER, ORG, LOC).
2. PhoNER_COVID19 từ VinAI Research (10 nhãn thực thể chuyên sâu).
3. Hướng dẫn nạp VLSP 2016 / 2018 NER.
"""

import os
import json
import sys

def ensure_data_dir():
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    return data_dir

def download_wikiann_vietnamese():
    print("=" * 60)
    print("📥 1. Đang tải WikiANN Vietnamese (PAN-X vi) từ Hugging Face...")
    print("=" * 60)
    try:
        from datasets import load_dataset
        # WikiANN Vietnamese contains train (20,000), validation (10,000), test (10,000)
        ds = load_dataset("wikiann", "vi")
        data_dir = ensure_data_dir()
        
        tag_names = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
        
        for split in ["train", "validation", "test"]:
            out_file = os.path.join(data_dir, f"wikiann_vi_{split}.conll")
            sample_count = len(ds[split])
            print(f"-> Xuất {split} ({sample_count} câu) ra {out_file}...")
            
            with open(out_file, "w", encoding="utf-8") as f:
                for item in ds[split]:
                    tokens = item["tokens"]
                    tags = item["ner_tags"]
                    for token, tag_id in zip(tokens, tags):
                        tag_str = tag_names[tag_id] if tag_id < len(tag_names) else "O"
                        f.write(f"{token}\t{tag_str}\n")
                    f.write("\n")
                    
        print(f"✅ Đã tải và lưu thành công WikiANN (vi) vào thư mục: {data_dir}")
        return True
    except Exception as e:
        print(f"⚠️ Lưu ý khi tải WikiANN: {e}")
        print("Mẹo: Đảm bảo đã cài đặt `pip install datasets` và có kết nối Internet.")
        return False

def print_dataset_sources_guide():
    print("\n" + "=" * 70)
    print("📚 DANH SÁCH CÁC NGUỒN DỮ LIỆU GÁN NHÃN NER TIẾNG VIỆT CHUẨN MỰC:")
    print("=" * 70)
    print("""
1. 🇻🇳 BỘ DỮ LIỆU VLSP (Vietnamese Language and Speech Processing):
   - VLSP 2016 NER: Bộ dữ liệu chuẩn mực nhất của các kỳ thi VLSP, gồm 4 nhãn (PER, LOC, ORG, MISC).
     Link tải: https://vlsp.org.vn/resources-vlsp2016 hoặc GitHub 'undertheseanlp/vlsp2016'
   - VLSP 2018 NER: Mở rộng nhãn chi tiết cho báo chí và mạng xã hội.

2. 🤖 PHONER_COVID19 (VinAI Research):
   - Bộ dữ liệu do chính VinAI Research gán nhãn và công bố cùng mô hình PhoBERT.
   - Gồm hơn 35,000 thực thể thuộc 10 lớp: PATIENT_ID, NAME, AGE, GENDER, OCCUPATION, LOCATION, DATE, SYMPTOM, TRANSPORTATION, ORGANIZATION.
   - GitHub: https://github.com/VinAIResearch/PhoNER_COVID19
   - Hugging Face: https://huggingface.co/datasets/datnguyen/phoner_covid19

3. 🌐 WIKIANN VIETNAMESE (PAN-X vi):
   - Có sẵn trên Hugging Face Datasets: `load_dataset('wikiann', 'vi')`
   - Gồm 40,000 câu tiếng Việt chuẩn IOB2 (PER, ORG, LOC) được trích xuất từ Wikipedia tiếng Việt.

4. 🏥 BKAI VIETNAMESE BIOMED NER (Bách Khoa AI Lab):
   - Dữ liệu nhận diện thực thể y tế tiếng Việt (bệnh tật, thuốc, triệu chứng, giải phẫu).
   - Hugging Face: `bkai-foundation-models/vietnamese-biomed-ner`

5. 🛠️ STUDIO GÁN NHÃN CỦA DỰ ÁN NÀY (Tab Studio Gán Nhãn):
   - Mở giao diện Web tại http://localhost:3000 -> Tab "Studio Gán Nhãn"
   - Bạn có thể dán đoạn văn bản bất kỳ, AI hỗ trợ gán sơ bộ và bạn chỉnh sửa thủ công.
   - Bấm "Xuất tệp CoNLL (IOB2)" để tải về huấn luyện trực tiếp cho CRF, Bi-LSTM-CRF, hoặc PhoBERT!
""")
    print("=" * 70)

if __name__ == "__main__":
    print_dataset_sources_guide()
    if "--download-wikiann" in sys.argv or "-d" in sys.argv:
        download_wikiann_vietnamese()
    else:
        print("\n💡 Chạy lệnh sau để tự động tải 40,000 câu WikiANN (vi) về máy:")
        print("   python download_datasets.py --download-wikiann\n")
