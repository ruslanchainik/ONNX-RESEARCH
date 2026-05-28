"""Build comparison charts from python_bench.csv + cpp_bench_*.txt."""
from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_python() -> dict[str, dict]:
    out = {}
    with (RESULTS / "python_bench.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["engine"]] = {
                "mean_ms": float(row["mean_ms"]),
                "p95_ms": float(row["p95_ms"]),
                "rss_delta_mb": float(row["rss_delta_mb"]),
            }
    return out


def load_cpp(path: Path) -> dict[str, dict]:
    """Parse 'ort_batch1 cold=... mean=... p50=... p95=... ...' lines."""
    out = {}
    pat = re.compile(
        r"^(\S+)\s+cold=([\d.]+)\s+mean=([\d.]+)\s+p50=([\d.]+)\s+p95=([\d.]+)"
        r"\s+min=([\d.]+)\s+rss_before=([\d.]+)MB\s+rss_peak=([\d.]+)MB"
    )
    for line in path.read_text().splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        out[m.group(1)] = {
            "mean_ms": float(m.group(3)),
            "p95_ms": float(m.group(5)),
            "rss_peak_mb": float(m.group(8)),
        }
    return out


def bar_chart(ax, labels, values, colors, title, ylabel, log=False):
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:g}",
                ha="center", va="bottom", fontsize=8)
    for label in ax.get_xticklabels():
        label.set_rotation(15)
        label.set_ha("right")


def main():
    py = load_python()
    rf_cpp = load_cpp(RESULTS / "cpp_bench_rf.txt")
    mlp_cpp = load_cpp(RESULTS / "cpp_bench_mlp.txt")

    # Colors: native = gray, ONNX Python = blue, ONNX C++ = orange
    C_NATIVE, C_PY, C_CPP = "#888888", "#3b7dd8", "#e07b00"

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(
        "ONNX Runtime vs native: sklearn RF и PyTorch MLP\n"
        "load_digits (10 классов, 64 фичи, 360 теста), 1 поток, 1000 горячих прогонов",
        fontsize=12,
    )

    # --- RF latency ---
    ax = axes[0, 0]
    labels = ["sklearn\n(Win/Python)", "ORT\n(Win/Python)", "ORT\n(Linux/C++)"]
    b1 = [py["sklearn_rf_batch1"]["mean_ms"],
          py["onnx_rf_batch1"]["mean_ms"],
          rf_cpp["ort_batch1"]["mean_ms"]]
    bN = [py["sklearn_rf_batchN"]["mean_ms"],
          py["onnx_rf_batchN"]["mean_ms"],
          rf_cpp["ort_batchN"]["mean_ms"]]
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w/2, b1, w, label="batch=1", color=[C_NATIVE, C_PY, C_CPP], edgecolor="black", linewidth=0.5)
    ax.bar(x + w/2, bN, w, label="batch=360", color=[C_NATIVE, C_PY, C_CPP], edgecolor="black", linewidth=0.5, hatch="//")
    for xi, v in zip(x - w/2, b1):
        ax.text(xi, v, f"{v:g}", ha="center", va="bottom", fontsize=8)
    for xi, v in zip(x + w/2, bN):
        ax.text(xi, v, f"{v:g}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Среднее время инференса, мс")
    ax.set_title("RandomForest — латентность (лог-шкала)")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # --- MLP latency ---
    ax = axes[0, 1]
    labels = ["PyTorch\n(Win/Python)", "ORT\n(Win/Python)", "ORT\n(Linux/C++)"]
    b1 = [py["torch_mlp_batch1"]["mean_ms"],
          py["onnx_mlp_batch1"]["mean_ms"],
          mlp_cpp["ort_batch1"]["mean_ms"]]
    bN = [py["torch_mlp_batchN"]["mean_ms"],
          py["onnx_mlp_batchN"]["mean_ms"],
          mlp_cpp["ort_batchN"]["mean_ms"]]
    x = np.arange(len(labels))
    ax.bar(x - w/2, b1, w, label="batch=1", color=[C_NATIVE, C_PY, C_CPP], edgecolor="black", linewidth=0.5)
    ax.bar(x + w/2, bN, w, label="batch=360", color=[C_NATIVE, C_PY, C_CPP], edgecolor="black", linewidth=0.5, hatch="//")
    for xi, v in zip(x - w/2, b1):
        ax.text(xi, v, f"{v:g}", ha="center", va="bottom", fontsize=8)
    for xi, v in zip(x + w/2, bN):
        ax.text(xi, v, f"{v:g}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Среднее время инференса, мс")
    ax.set_title("MLP — латентность (лог-шкала)")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # --- Speedup vs native (batch=1) ---
    ax = axes[1, 0]
    rf_speedups = [
        py["sklearn_rf_batch1"]["mean_ms"] / py["onnx_rf_batch1"]["mean_ms"],
        py["sklearn_rf_batch1"]["mean_ms"] / rf_cpp["ort_batch1"]["mean_ms"],
    ]
    mlp_speedups = [
        py["torch_mlp_batch1"]["mean_ms"] / py["onnx_mlp_batch1"]["mean_ms"],
        py["torch_mlp_batch1"]["mean_ms"] / mlp_cpp["ort_batch1"]["mean_ms"],
    ]
    x = np.arange(2)
    ax.bar(x - w/2, rf_speedups, w, label="RandomForest", color=C_PY, edgecolor="black", linewidth=0.5)
    ax.bar(x + w/2, mlp_speedups, w, label="MLP", color=C_CPP, edgecolor="black", linewidth=0.5)
    for xi, v in zip(x - w/2, rf_speedups):
        ax.text(xi, v, f"{v:.0f}×", ha="center", va="bottom", fontsize=9)
    for xi, v in zip(x + w/2, mlp_speedups):
        ax.text(xi, v, f"{v:.0f}×", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["ORT Python", "ORT C++"])
    ax.set_ylabel("Ускорение vs native (batch=1)")
    ax.set_title("Во сколько раз ORT быстрее native (batch=1)")
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # --- Memory ---
    ax = axes[1, 1]
    labels = ["sklearn RF\n(Δ)", "ORT RF Python\n(Δ)", "ORT RF C++\n(total)",
              "PyTorch MLP\n(Δ)", "ORT MLP Python\n(Δ)", "ORT MLP C++\n(total)"]
    vals = [
        py["sklearn_rf_batch1"]["rss_delta_mb"],
        py["onnx_rf_batch1"]["rss_delta_mb"],
        rf_cpp["ort_batch1"]["rss_peak_mb"],
        py["torch_mlp_batch1"]["rss_delta_mb"],
        py["onnx_mlp_batch1"]["rss_delta_mb"],
        mlp_cpp["ort_batch1"]["rss_peak_mb"],
    ]
    colors = [C_NATIVE, C_PY, C_CPP, C_NATIVE, C_PY, C_CPP]
    bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v, f"{v:g}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("RSS, MB")
    ax.set_title("Память: Δ для Python (только модель), total для C++ (процесс целиком)")
    for label in ax.get_xticklabels():
        label.set_rotation(20)
        label.set_ha("right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = RESULTS / "comparison.png"
    fig.savefig(out, dpi=140)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
