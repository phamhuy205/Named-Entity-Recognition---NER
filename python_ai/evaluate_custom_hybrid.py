# -*- coding: utf-8 -*-
"""Deprecated entry point - kept so older notes/links keep working.

The evaluation logic now lives in:

    phobert_model.py    scores the PhoBERT checkpoint and its hybrid variant
    evaluate_all.py     scores all four models and writes results/benchmark.json

This wrapper simply forwards to ``phobert_model``.
"""

import os
import sys

import phobert_model

sys.stderr.write(
    "[deprecated] evaluate_custom_hybrid.py -> chay `python phobert_model.py` "
    "hoac `python evaluate_all.py --test-set both` de cham diem tat ca.\n"
)

if __name__ == "__main__":
    argv = sys.argv[1:]
    # `python evaluate_custom_hybrid.py <n>` used to mean "first n test sentences".
    if argv and argv[0].isdigit():
        argv = ["--max-sentences", argv[0], *argv[1:]]
    sys.argv = [os.path.basename(__file__), *argv]
    phobert_model.main()
