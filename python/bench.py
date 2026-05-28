"""
Benchmark four engines on identical inputs:

  1. sklearn RandomForest (native .pkl, predict_proba)
  2. RandomForest ONNX via onnxruntime
  3. PyTorch MLP (eager mode, float32, CPU)
  4. PyTorch MLP ONNX via onnxruntime

For each engine we measure:
  - prediction agreement vs the native baseline (sanity check)
  - cold latency (first call after model load) — proxy for graph init / JIT
  - mean / p50 / p95 latency over N hot calls, batch=1 and batch=full-test
  - peak RSS delta (MB) during the hot loop

Results are written as CSV to results/python_bench.csv.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import psutil
import torch

from train_and_export import MLP

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

N_HOT = 1000
N_WARMUP = 50


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024


def time_loop(fn, n: int) -> list[float]:
    times = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns() - t0) / 1e6)  # ms
    return times


def summarize(name: str, times: list[float], rss_before: float, rss_peak: float, cold_ms: float):
    arr = np.array(times)
    return {
        "engine": name,
        "n": len(times),
        "cold_ms": round(cold_ms, 4),
        "mean_ms": round(arr.mean(), 4),
        "p50_ms": round(np.percentile(arr, 50), 4),
        "p95_ms": round(np.percentile(arr, 95), 4),
        "min_ms": round(arr.min(), 4),
        "rss_before_mb": round(rss_before, 2),
        "rss_peak_mb": round(rss_peak, 2),
        "rss_delta_mb": round(rss_peak - rss_before, 2),
    }


def bench(name: str, build_fn, run_fn, n_hot: int):
    """build_fn() -> handle; run_fn(handle) -> output (called once)."""
    gc.collect()
    rss_before = rss_mb()
    handle = build_fn()
    # Cold call
    t0 = time.perf_counter_ns()
    run_fn(handle)
    cold_ms = (time.perf_counter_ns() - t0) / 1e6
    # Warmup
    for _ in range(N_WARMUP):
        run_fn(handle)
    # Hot loop with RSS tracking
    rss_peak = rss_mb()
    times = []
    for i in range(n_hot):
        t0 = time.perf_counter_ns()
        run_fn(handle)
        times.append((time.perf_counter_ns() - t0) / 1e6)
        if i % 50 == 0:
            r = rss_mb()
            if r > rss_peak:
                rss_peak = r
    return summarize(name, times, rss_before, rss_peak, cold_ms)


def main():
    X = np.load(MODELS / "X_test.npy").astype(np.float32)
    meta = json.loads((MODELS / "meta.json").read_text())
    n_features = meta["n_features"]
    x1 = X[:1]  # batch=1
    xN = X      # full batch

    results: list[dict] = []

    # ---- 1. sklearn RF native ----
    def build_rf():
        return joblib.load(MODELS / "rf.pkl")

    rf = build_rf()
    baseline_rf = rf.predict_proba(X)  # for agreement check

    results.append(bench("sklearn_rf_batch1", build_rf, lambda m: m.predict_proba(x1), N_HOT))
    results.append(bench("sklearn_rf_batchN", build_rf, lambda m: m.predict_proba(xN), N_HOT))

    # ---- 2. RF ONNX ----
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1

    def build_rf_onnx():
        return ort.InferenceSession(str(MODELS / "rf.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    rf_sess = build_rf_onnx()
    rf_in = rf_sess.get_inputs()[0].name
    rf_out_names = [o.name for o in rf_sess.get_outputs()]
    # locate the probabilities output (zipmap disabled → second output is probs)
    onnx_rf_probs = rf_sess.run(rf_out_names, {rf_in: X})[1]
    rf_diff = float(np.max(np.abs(onnx_rf_probs - baseline_rf)))
    print(f"RF native vs ONNX max abs diff: {rf_diff:.6f}")

    results.append(bench("onnx_rf_batch1", build_rf_onnx,
                         lambda s: s.run(None, {rf_in: x1}), N_HOT))
    results.append(bench("onnx_rf_batchN", build_rf_onnx,
                         lambda s: s.run(None, {rf_in: xN}), N_HOT))

    # ---- 3. PyTorch MLP eager ----
    def build_mlp():
        m = MLP(n_features)
        m.load_state_dict(torch.load(MODELS / "mlp.pt", weights_only=True))
        m.eval()
        return m

    torch.set_num_threads(1)
    mlp = build_mlp()
    with torch.no_grad():
        baseline_mlp = mlp(torch.from_numpy(X)).numpy()

    def run_mlp(m, x):
        with torch.no_grad():
            return m(torch.from_numpy(x)).numpy()

    results.append(bench("torch_mlp_batch1", build_mlp, lambda m: run_mlp(m, x1), N_HOT))
    results.append(bench("torch_mlp_batchN", build_mlp, lambda m: run_mlp(m, xN), N_HOT))

    # ---- 4. MLP ONNX ----
    def build_mlp_onnx():
        return ort.InferenceSession(str(MODELS / "mlp.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    mlp_sess = build_mlp_onnx()
    mlp_in = mlp_sess.get_inputs()[0].name
    onnx_mlp_logits = mlp_sess.run(None, {mlp_in: X})[0]
    mlp_diff = float(np.max(np.abs(onnx_mlp_logits - baseline_mlp)))
    print(f"MLP native vs ONNX max abs diff: {mlp_diff:.6f}")

    results.append(bench("onnx_mlp_batch1", build_mlp_onnx,
                         lambda s: s.run(None, {mlp_in: x1}), N_HOT))
    results.append(bench("onnx_mlp_batchN", build_mlp_onnx,
                         lambda s: s.run(None, {mlp_in: xN}), N_HOT))

    # ---- Write CSV ----
    out = RESULTS / "python_bench.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\nWrote {out}")

    # Pretty print
    print()
    hdr = f"{'engine':<22} {'cold_ms':>9} {'mean_ms':>9} {'p95_ms':>9} {'rss_delta_mb':>13}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['engine']:<22} {r['cold_ms']:>9} {r['mean_ms']:>9} {r['p95_ms']:>9} {r['rss_delta_mb']:>13}")


if __name__ == "__main__":
    main()
