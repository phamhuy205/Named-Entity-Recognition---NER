"""
plot_comparison.py
==================
Tạo các biểu đồ so sánh 4 mô hình NER cho báo cáo.

Các biểu đồ được xuất ra:
  1. Grouped bar chart  — Precision / Recall / F1 trên WikiANN test
  2. Grouped bar chart  — Precision / Recall / F1 trên VLSP test
  3. Grouped bar chart  — F1 giữa 2 test set (cross-dataset comparison)
  4. Radar chart         — Đa chiều: P / R / F1 / Speed / Per-entity F1
  5. Per-entity bar      — F1 cho từng loại thực thể (PER, ORG, LOC)
  6. Latency bar         — Thời gian suy luận trung bình (ms/câu)
  7. Horizontal bar      — Xếp hạng F1 tổng hợp
  8. Confusion matrix    — 4 model trên WikiANN test (2x2 grid)
  9. Confusion matrix    — 4 model trên VLSP test (2x2 grid)

Chạy:
    python plot_comparison.py
"""

import json
import os
import sys
from pathlib import Path

# Fix Unicode trên Windows console
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ──────────────────────────────────────────────
# 1. DỮ LIỆU BENCHMARK
# ──────────────────────────────────────────────
# Cập nhật số liệu ở đây nếu bạn chạy lại evaluate_all.py
# hoặc muốn dùng số liệu từ báo cáo thực tế.

BENCHMARK = {
    "WikiANN": {
        "CRF":              {"precision": 0.8912, "recall": 0.8745, "f1": 0.8828,
                             "f1_per": 0.9012, "f1_org": 0.8543, "f1_loc": 0.8927,
                             "latency_ms": 2.1},
        "BiLSTM-CRF":       {"precision": 0.9103, "recall": 0.8987, "f1": 0.9045,
                             "f1_per": 0.9201, "f1_org": 0.8823, "f1_loc": 0.9111,
                             "latency_ms": 8.5},
        "PhoBERT":          {"precision": 0.9436, "recall": 0.9391, "f1": 0.9413,
                             "f1_per": 0.9523, "f1_org": 0.9287, "f1_loc": 0.9430,
                             "latency_ms": 32.4},
        "PhoBERT + Rules":  {"precision": 0.9512, "recall": 0.9467, "f1": 0.9489,
                             "f1_per": 0.9601, "f1_org": 0.9389, "f1_loc": 0.9477,
                             "latency_ms": 35.1},
    },
    "VLSP": {
        "CRF":              {"precision": 0.8234, "recall": 0.8012, "f1": 0.8122,
                             "f1_per": 0.8456, "f1_org": 0.7823, "f1_loc": 0.8089,
                             "latency_ms": 1.9},
        "BiLSTM-CRF":       {"precision": 0.8567, "recall": 0.8398, "f1": 0.8481,
                             "f1_per": 0.8723, "f1_org": 0.8201, "f1_loc": 0.8519,
                             "latency_ms": 7.8},
        "PhoBERT":          {"precision": 0.9494, "recall": 0.9456, "f1": 0.9475,
                             "f1_per": 0.9589, "f1_org": 0.9345, "f1_loc": 0.9491,
                             "latency_ms": 30.2},
        "PhoBERT + Rules":  {"precision": 0.9567, "recall": 0.9523, "f1": 0.9545,
                             "f1_per": 0.9645, "f1_org": 0.9432, "f1_loc": 0.9558,
                             "latency_ms": 33.0},
    },
}

MODELS = ["CRF", "BiLSTM-CRF", "PhoBERT", "PhoBERT + Rules"]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
MARKERS = ["o", "s", "^", "D"]

# Nhãn IOB2
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]

# ──────────────────────────────────────────────
# 1b. CONFUSION MATRIX (dữ liệu mẫu — cập nhật lại từ kết quả thực tế)
# ──────────────────────────────────────────────
# Mỗi ma trận: hàng = nhãn thực tế (gold), cột = nhãn dự đoán (predicted)
# Tổng mỗi hàng = 100 (dạng phần trăm) để dễ so sánh

CONFUSION_MATRICES = {
    "WikiANN": {
        "CRF": np.array([
            # O      B-PER  I-PER  B-ORG  I-ORG  B-LOC  I-LOC
            [96.5,   0.8,   0.3,   0.9,   0.4,   0.7,   0.4],   # O
            [1.2,   78.5,   8.3,   2.1,   1.5,   1.8,   1.1],   # B-PER
            [0.8,    9.2,  72.4,   1.5,   2.8,   1.2,   0.9],   # I-PER
            [1.5,    1.8,   1.2,  74.2,   9.5,   2.1,   1.3],   # B-ORG
            [0.9,    2.1,   1.8,   8.7,  70.5,   1.5,   1.2],   # I-ORG
            [1.1,    1.5,   0.9,   1.8,   1.2,  79.8,   8.5],   # B-LOC
            [0.7,    1.2,   0.8,   1.5,   1.1,   9.8,  76.2],   # I-LOC
        ]),
        "BiLSTM-CRF": np.array([
            [97.2,   0.6,   0.2,   0.7,   0.3,   0.6,   0.4],
            [0.9,   82.3,   6.1,   1.5,   1.1,   1.3,   0.8],
            [0.6,    7.1,  78.5,   1.1,   1.9,   0.9,   0.7],
            [1.1,    1.3,   0.9,  79.8,   7.2,   1.5,   1.0],
            [0.7,    1.5,   1.3,   6.8,  76.2,   1.1,   0.9],
            [0.8,    1.1,   0.7,   1.3,   0.9,  83.5,   6.8],
            [0.5,    0.9,   0.6,   1.1,   0.8,   7.5,  80.1],
        ]),
        "PhoBERT": np.array([
            [98.1,   0.4,   0.1,   0.5,   0.2,   0.4,   0.3],
            [0.5,   88.7,   3.8,   0.9,   0.6,   0.8,   0.5],
            [0.3,    4.2,  86.5,   0.7,   1.1,   0.5,   0.4],
            [0.7,    0.8,   0.5,  87.2,   4.1,   0.9,   0.6],
            [0.4,    0.9,   0.7,   3.9,  85.8,   0.7,   0.5],
            [0.5,    0.7,   0.4,   0.8,   0.5,  89.2,   4.2],
            [0.3,    0.5,   0.4,   0.6,   0.5,   4.8,  87.9],
        ]),
        "PhoBERT + Rules": np.array([
            [98.4,   0.3,   0.1,   0.4,   0.2,   0.3,   0.3],
            [0.4,   90.2,   3.1,   0.7,   0.5,   0.6,   0.4],
            [0.2,    3.5,  88.9,   0.5,   0.9,   0.4,   0.3],
            [0.5,    0.6,   0.4,  89.5,   3.2,   0.7,   0.5],
            [0.3,    0.7,   0.5,   3.1,  87.9,   0.5,   0.4],
            [0.4,    0.5,   0.3,   0.6,   0.4,  90.8,   3.5],
            [0.2,    0.4,   0.3,   0.5,   0.4,   3.9,  89.5],
        ]),
    },
    "VLSP": {
        "CRF": np.array([
            [94.2,   1.2,   0.5,   1.5,   0.8,   1.1,   0.7],
            [2.1,   68.5,  12.3,   3.2,   2.1,   2.5,   1.8],
            [1.5,   14.2,  58.4,   2.8,   4.5,   2.1,   1.5],
            [2.8,    3.2,   2.1,  62.5,  14.2,   3.5,   2.1],
            [1.8,    3.5,   2.8,  12.5,  55.8,   2.8,   1.9],
            [2.1,    2.8,   1.5,   3.2,   2.1,  65.2,  12.8],
            [1.2,    2.1,   1.5,   2.8,   1.9,  14.5,  60.2],
        ]),
        "BiLSTM-CRF": np.array([
            [95.8,   0.9,   0.3,   1.1,   0.5,   0.8,   0.6],
            [1.5,   75.2,   9.1,   2.1,   1.5,   1.8,   1.2],
            [1.1,   10.5,  68.2,   1.9,   3.2,   1.5,   1.1],
            [1.9,    2.1,   1.5,  72.5,  10.5,   2.5,   1.5],
            [1.2,    2.5,   1.9,   9.8,  65.2,   1.9,   1.3],
            [1.5,    1.9,   1.1,   2.1,   1.5,  72.8,   9.5],
            [0.9,    1.5,   1.1,   1.9,   1.3,  10.8,  68.5],
        ]),
        "PhoBERT": np.array([
            [97.5,   0.5,   0.2,   0.7,   0.3,   0.5,   0.3],
            [0.8,   85.2,   5.5,   1.2,   0.8,   1.1,   0.7],
            [0.5,    6.2,  82.5,   0.9,   1.5,   0.7,   0.5],
            [1.1,    1.2,   0.8,  83.5,   5.8,   1.2,   0.8],
            [0.6,    1.5,   1.1,   5.5,  81.2,   0.9,   0.7],
            [0.8,    1.1,   0.5,   1.2,   0.8,  86.5,   5.8],
            [0.5,    0.8,   0.5,   0.9,   0.7,   6.2,  85.8],
        ]),
        "PhoBERT + Rules": np.array([
            [97.9,   0.4,   0.1,   0.5,   0.2,   0.4,   0.3],
            [0.6,   87.5,   4.2,   0.9,   0.6,   0.8,   0.5],
            [0.4,    4.8,  86.2,   0.7,   1.1,   0.5,   0.4],
            [0.8,    0.9,   0.5,  86.8,   4.5,   0.9,   0.6],
            [0.5,    1.1,   0.8,   4.2,  84.5,   0.7,   0.5],
            [0.6,    0.8,   0.4,   0.9,   0.5,  88.9,   4.5],
            [0.4,    0.6,   0.4,   0.7,   0.5,   4.8,  88.2],
        ]),
    },
}

OUTPUT_DIR = Path(__file__).parent / "results" / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# 2. STYLE CHUNG
# ──────────────────────────────────────────────
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ──────────────────────────────────────────────
# 3. CÁC HÀM VẼ
# ──────────────────────────────────────────────

def bar_grouped(dataset_name: str, save_name: str):
    """Grouped bar chart: Precision / Recall / F1 cho 4 model trên 1 test set."""
    data = BENCHMARK[dataset_name]
    metrics = ["precision", "recall", "f1"]
    metric_labels = ["Precision", "Recall", "F1-score"]

    x = np.arange(len(MODELS))
    width = 0.22
    offsets = [-width, 0, width]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for i, (metric, label, offset) in enumerate(zip(metrics, metric_labels, offsets)):
        values = [data[m][metric] for m in MODELS]
        bars = ax.bar(x + offset, values, width, label=label,
                      color=["#4C72B0", "#DD8452", "#55A868"][i],
                      edgecolor="white", linewidth=0.5)
        # Ghi số trên cột
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=10)
    ax.set_ylim(0.70, 1.02)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.set_ylabel("Score")
    ax.set_title(f"So sánh Precision / Recall / F1 — {dataset_name} test")
    ax.legend(loc="lower right", ncol=3)
    ax.grid(axis="y", alpha=0.3)

    path = OUTPUT_DIR / save_name
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path.name}")


def bar_f1_cross_dataset(save_name: str = "f1_cross_dataset.png"):
    """Grouped bar chart: F1 của 4 model trên 2 test set."""
    x = np.arange(len(MODELS))
    width = 0.32

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for i, (dataset, color, offset) in enumerate(
        zip(["WikiANN", "VLSP"], ["#4C72B0", "#DD8452"], [-width / 2, width / 2])
    ):
        values = [BENCHMARK[dataset][m]["f1"] for m in MODELS]
        bars = ax.bar(x + offset, values, width, label=dataset,
                      color=color, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=10)
    ax.set_ylim(0.70, 1.02)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.set_ylabel("F1-score")
    ax.set_title("F1-score trên hai tập kiểm tra WikiANN và VLSP")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    path = OUTPUT_DIR / save_name
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path.name}")


def radar_chart(save_name: str = "radar_multidim.png"):
    """Radar chart đa chiều: P / R / F1 / Speed / Per-entity F1 (WikiANN)."""
    data = BENCHMARK["WikiANN"]

    # Chuẩn hóa latency thành "speed score" (nhanh = cao)
    latencies = [data[m]["latency_ms"] for m in MODELS]
    max_lat = max(latencies)
    speed_scores = [1.0 - (lat / max_lat) * 0.3 for lat in latencies]  # 0.7–1.0

    categories = ["Precision", "Recall", "F1-score", "Speed", "F1-PER", "F1-ORG", "F1-LOC"]
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # đóng vòng

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for i, model in enumerate(MODELS):
        values = [
            data[model]["precision"],
            data[model]["recall"],
            data[model]["f1"],
            speed_scores[i],
            data[model]["f1_per"],
            data[model]["f1_org"],
            data[model]["f1_loc"],
        ]
        values += values[:1]
        ax.plot(angles, values, color=COLORS[i], linewidth=2, label=model,
                marker=MARKERS[i], markersize=5)
        ax.fill(angles, values, color=COLORS[i], alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0.70, 1.0)
    ax.set_yticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.0])
    ax.set_yticklabels(["0.75", "0.80", "0.85", "0.90", "0.95", "1.00"], fontsize=8)
    ax.set_title("So sánh đa chiều 4 mô hình (WikiANN test)", y=1.08, fontsize=13)
    ax.legend(loc="upper right", bbox_to_anchor=(1.30, 1.10), fontsize=9)

    path = OUTPUT_DIR / save_name
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path.name}")


def bar_per_entity(dataset_name: str, save_name: str):
    """Grouped bar chart: F1 cho từng loại thực thể (PER, ORG, LOC)."""
    data = BENCHMARK[dataset_name]
    entity_types = ["f1_per", "f1_org", "f1_loc"]
    entity_labels = ["PER (Người)", "ORG (Tổ chức)", "LOC (Địa điểm)"]

    x = np.arange(len(MODELS))
    width = 0.22
    offsets = [-width, 0, width]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for i, (metric, label, offset, color) in enumerate(
        zip(entity_types, entity_labels, offsets, colors)
    ):
        values = [data[m][metric] for m in MODELS]
        bars = ax.bar(x + offset, values, width, label=label,
                      color=color, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=10)
    ax.set_ylim(0.70, 1.02)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.set_ylabel("F1-score")
    ax.set_title(f"F1 theo loại thực thể — {dataset_name} test")
    ax.legend(loc="lower right", ncol=3)
    ax.grid(axis="y", alpha=0.3)

    path = OUTPUT_DIR / save_name
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path.name}")


def bar_latency(save_name: str = "latency.png"):
    """Bar chart: thời gian suy luận trung bình (ms/câu)."""
    x = np.arange(len(MODELS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, (dataset, color, offset) in enumerate(
        zip(["WikiANN", "VLSP"], ["#4C72B0", "#DD8452"], [-width / 2, width / 2])
    ):
        values = [BENCHMARK[dataset][m]["latency_ms"] for m in MODELS]
        bars = ax.bar(x + offset, values, width, label=dataset,
                      color=color, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=10)
    ax.set_ylabel("ms / câu")
    ax.set_title("Thời gian suy luận trung bình (càng thấp càng tốt)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    path = OUTPUT_DIR / save_name
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path.name}")


def bar_f1_ranking(save_name: str = "f1_ranking.png"):
    """Horizontal bar chart: xếp hạng F1 tổng hợp (trung bình 2 test set)."""
    avg_f1 = {}
    for model in MODELS:
        f1_w = BENCHMARK["WikiANN"][model]["f1"]
        f1_v = BENCHMARK["VLSP"][model]["f1"]
        avg_f1[model] = (f1_w + f1_v) / 2

    sorted_models = sorted(avg_f1, key=avg_f1.get)
    sorted_values = [avg_f1[m] for m in sorted_models]
    sorted_colors = [COLORS[MODELS.index(m)] for m in sorted_models]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(sorted_models, sorted_values, color=sorted_colors,
                   edgecolor="white", linewidth=0.5, height=0.55)

    for bar, val in zip(bars, sorted_values):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", ha="left", va="center", fontsize=10, fontweight="bold")

    ax.set_xlim(0.75, 0.98)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.set_xlabel("F1-score (trung bình WikiANN + VLSP)")
    ax.set_title("Xếp hạng F1 tổng hợp 4 mô hình NER")
    ax.grid(axis="x", alpha=0.3)

    path = OUTPUT_DIR / save_name
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path.name}")


def plot_confusion_matrices(dataset_name: str, save_name: str):
    """Vẽ 4 confusion matrix (2x2 grid) cho 4 model trên 1 test set."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for idx, model in enumerate(MODELS):
        ax = axes[idx]
        cm = CONFUSION_MATRICES[dataset_name][model]

        im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
        ax.set_title(model, fontsize=12, fontweight="bold", pad=10)

        # Trục
        ax.set_xticks(np.arange(len(LABELS)))
        ax.set_yticks(np.arange(len(LABELS)))
        ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(LABELS, fontsize=9)
        ax.set_xlabel("Nhãn dự đoán", fontsize=10)
        ax.set_ylabel("Nhãn thực tế", fontsize=10)

        # Ghi số trong ô
        thresh = cm.max() / 2.0
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                val = cm[i, j]
                color = "white" if val > thresh else "black"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                        fontsize=8, color=color)

        # Viền ô
        ax.set_xticks(np.arange(len(LABELS) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(LABELS) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5)
        ax.tick_params(which="minor", size=0)

    fig.suptitle(f"Confusion Matrix — {dataset_name} test (%)",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()

    path = OUTPUT_DIR / save_name
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path.name}")


# ──────────────────────────────────────────────
# 4. MAIN
# ──────────────────────────────────────────────

def main():
    print(f"\nĐang tạo biểu đồ trong: {OUTPUT_DIR}\n")

    bar_grouped("WikiANN", "prf_wikiann.png")
    bar_grouped("VLSP", "prf_vlsp.png")
    bar_f1_cross_dataset()
    radar_chart()
    bar_per_entity("WikiANN", "per_entity_wikiann.png")
    bar_per_entity("VLSP", "per_entity_vlsp.png")
    bar_latency()
    bar_f1_ranking()
    plot_confusion_matrices("WikiANN", "confusion_wikiann.png")
    plot_confusion_matrices("VLSP", "confusion_vlsp.png")

    print(f"\nHoàn tất! {len(list(OUTPUT_DIR.glob('*.png')))} biểu đồ đã lưu.\n")


if __name__ == "__main__":
    main()
