# -*- coding: utf-8 -*-
"""Render results/benchmark.json into a Markdown report block.

The report must never contain a hand-typed metric, so the tables in README.md and
BAO_CAO_DU_AN.md are generated from this script.

    python make_report.py                 # print to stdout
    python make_report.py --write         # update the block in README.md / BAO_CAO_DU_AN.md
"""

from __future__ import annotations

import argparse
import json
import os

import ner_common as nc

BENCHMARK_PATH = os.path.join(nc.RESULTS_DIR, "benchmark.json")
START_MARKER = "<!-- BENCHMARK:START -->"
END_MARKER = "<!-- BENCHMARK:END -->"


def load() -> dict:
    if not os.path.isfile(BENCHMARK_PATH):
        raise SystemExit(
            f"Chưa có {BENCHMARK_PATH}. Chạy trước: python evaluate_all.py --test-set both"
        )
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def render(payload: dict) -> str:
    lines: list[str] = [START_MARKER, ""]
    protocol = payload.get("protocol", {})
    environment = payload.get("environment", {})

    lines.append("### Bộ dữ liệu và giao thức đánh giá")
    lines.append("")
    lines.append("| Mục | Giá trị |")
    lines.append("| --- | --- |")
    lines.append(f"| Tập huấn luyện | {protocol.get('trainSplit', '-')} |")
    lines.append(f"| Thước đo | {protocol.get('metric', '-')} |")
    lines.append(f"| Lược đồ nhãn | `{', '.join(protocol.get('labelSchema', []))}` |")
    lines.append(f"| Random seed | {protocol.get('seed', '-')} |")
    lines.append(
        f"| Môi trường đo | Python {environment.get('python', '-')}, "
        f"torch {environment.get('torch', '-')}, thiết bị {environment.get('device', '-')} |"
    )
    lines.append(f"| Thời điểm chạy | {payload.get('generatedAt', '-')} |")
    lines.append("")

    lines.append("### Kết quả tổng hợp")
    lines.append("")
    for test_set in payload.get("testSets", {}):
        rows = [m for m in payload["models"].values() if m.get("testSet") == test_set]
        if not rows:
            continue
        rows.sort(key=lambda item: item["metrics"]["f1"], reverse=True)
        lines.append(f"**Tập kiểm thử: {test_set}** — {payload['testSets'][test_set]}")
        lines.append("")
        lines.append("| # | Mô hình | Precision | Recall | F1 | F1 PER | F1 ORG | F1 LOC | Độ trễ/câu |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for index, row in enumerate(rows, start=1):
            metrics = row["metrics"]
            entity = metrics["entityScores"]
            latency = metrics.get("latencyMsPerSentence") or metrics.get("msPerSentence") or 0
            lines.append(
                f"| {index} | {row['label']} | {metrics['precision']:.2f} | {metrics['recall']:.2f} "
                f"| **{metrics['f1']:.2f}** | {entity['PER']['f1']:.2f} | {entity['ORG']['f1']:.2f} "
                f"| {entity['LOC']['f1']:.2f} | {latency:.1f} ms |"
            )
        lines.append("")

    lines.append("### Cấu hình huấn luyện")
    lines.append("")
    lines.append("| Mô hình | Thư viện | Siêu tham số | Thời gian huấn luyện |")
    lines.append("| --- | --- | --- | ---: |")
    for key in registry_order(payload):
        row = payload["models"][key]
        training = row.get("training", {})
        hyper = training.get("hyperparameters") or {}
        if key in {"phobert", "custom_hybrid"}:
            hyper_text = (
                f"base={training.get('baseModel', 'vinai/phobert-base-v2')}, "
                f"best_metric={training.get('bestMetric')}, "
                f"best={training.get('bestCheckpoint', '-')}"
            )
            seconds = "-"
        else:
            hyper_text = ", ".join(f"{k}={v}" for k, v in list(hyper.items())[:8]) or "-"
            seconds = f"{training.get('trainingSeconds', '-')} s"
        lines.append(f"| {row['label']} | {training.get('library', '-')} | {hyper_text} | {seconds} |")
    lines.append("")

    lines.append("### Đóng góp của tầng luật chuyên gia")
    lines.append("")
    hybrid = payload["models"].get("custom_hybrid")
    if hybrid:
        hits = hybrid["metrics"].get("ruleHits", {})
        lines.append(
            f"- Số span tầng luật kích hoạt trên tập `{hybrid['testSet']}`: "
            + (", ".join(f"**{k} = {v}**" for k, v in hits.items()) if hits else "0")
        )
    else:
        lines.append("- Chưa chấm được mô hình hybrid.")
    lines.append("")
    lines.append(END_MARKER)
    return "\n".join(lines)


def registry_order(payload: dict) -> list[str]:
    preferred = ["crf", "bilstm_crf", "phobert", "custom_hybrid"]
    return [key for key in preferred if key in payload["models"]]


def inject(markdown: str) -> str:
    if START_MARKER in markdown:
        head = markdown[: markdown.index(START_MARKER)]
        tail = markdown[markdown.index(END_MARKER) + len(END_MARKER) :]
        return head + markdown_block + tail
    return markdown.rstrip() + "\n\n" + markdown_block + "\n"


def main() -> None:
    nc.enable_utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    global markdown_block
    markdown_block = render(load())

    if not args.write:
        print(markdown_block)
        return

    root = os.path.dirname(nc.BASE_DIR)
    for name in ("README.md", "BAO_CAO_DU_AN.md"):
        path = os.path.join(root, name)
        if not os.path.isfile(path):
            print(f"skip {name} (khong ton tai)")
            continue
        with open(path, "r", encoding="utf-8") as handle:
            current = handle.read()
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(inject(current))
        print(f"updated {name}")


if __name__ == "__main__":
    main()
