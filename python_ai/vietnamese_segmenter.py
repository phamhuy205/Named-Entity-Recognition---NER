# -*- coding: utf-8 -*-
"""
Vietnamese Word Segmentation & Tokenizer Utilities
Phục vụ tiền xử lý từ ghép cho PhoBERT (VinAI)
"""
import re
try:
    from pyvi import ViTokenizer, ViPosTagger
    PYVI_AVAILABLE = True
except ImportError:
    PYVI_AVAILABLE = False


def segment_vietnamese_text(text: str) -> str:
    """
    Tách từ tiếng Việt thành các cụm từ ghép nối bằng dấu gạch dưới `_`
    Ví dụ: 'Thủ tướng Phạm Minh Chính thăm thành phố Đà Nẵng'
       -> 'Thủ_tướng Phạm_Minh_Chính thăm thành_phố Đà_Nẵng'
    """
    if not text or not text.strip():
        return ""

    if PYVI_AVAILABLE:
        return ViTokenizer.tokenize(text.strip())

    # Fallback tách từ bằng regex cơ bản nếu chưa cài pyvi
    words = text.strip().split()
    return " ".join(words)


def tokenize_with_postag(text: str):
    """
    Tách từ kèm gán nhãn từ loại (POS Tag) bằng PyVi
    """
    if PYVI_AVAILABLE:
        try:
            tokens, tags = ViPosTagger.postagging(ViTokenizer.tokenize(text))
            return list(zip(tokens, tags))
        except Exception:
            pass

    words = text.strip().split()
    return [(w, "Np" if w[0].isupper() else "N") for w in words]
