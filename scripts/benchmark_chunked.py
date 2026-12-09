#!/usr/bin/env python3
"""同机单线程新旧分块梯度阶段本地测速。

对同一请求分别跑：
  * 旧路径 CTC_LEGACY_DENSE_POSTERIOR=1：稠密 g[T,V] 后验（随 V 分配/循环）；
  * 新路径（默认）：C++ 去重标签稀疏聚合 coef[T,M]（M<=L+1，与 V 无关）。

单线程：torch.set_num_threads(1)。先预热再计时，报告分块梯度阶段（阶段 B：
逐块重算 α/β + 后验聚合 + 块内代理反传）耗时中位数与后验缓冲峰值字节。

用法（在 /workspace 下）：
  python scripts/benchmark_chunked.py examples/large_vocab_v64.json \
                                      examples/large_vocab_v8192.json
  python scripts/benchmark.py                 # 不带参数则使用默认两份请求
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402


def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_once(payload: dict, legacy: bool) -> dict:
    os.environ["CTC_LEGACY_DENSE_POSTERIOR"] = "1" if legacy else "0"
    # 延迟导入以确保环境开关生效
    from app import ctc_chunk as cc
    cc.LEGACY_DENSE_POSTERIOR = legacy
    t0 = time.perf_counter()
    res = cc.run_verification(payload)
    wall = time.perf_counter() - t0
    if not res["legal_alignment"]:
        raise RuntimeError(f"请求无合法对齐：{res.get('reason')}")
    al = res["alignment"]
    return {
        "wall_s": wall,
        "phase_b_s": al["phase_b_gradient_seconds"],
        "phase_a_s": al["phase_a_seconds"],
        "posterior_peak_bytes": al["posterior_buffer_peak_bytes"],
        "alignment_peak_bytes": al["alignment_state_peak_bytes"],
        "backend": al["posterior_backend"],
        "passed": res["comparison"]["passed"],
        "max_err": res["comparison"]["max_abs_error_overall"],
        "loss": res["loss"]["chunked_sum"],
        "M": al["sparse_unique_label_columns_peak"],
    }


def bench(payload: dict, legacy: bool, warmup: int, repeats: int) -> dict:
    for _ in range(warmup):
        run_once(payload, legacy)
    times, phase_b, phase_a = [], [], []
    last = None
    for _ in range(repeats):
        last = run_once(payload, legacy)
        times.append(last["wall_s"])
        phase_b.append(last["phase_b_s"])
        phase_a.append(last["phase_a_s"])
    return {
        "median_s": statistics.median(times),
        "min_s": min(times),
        "median_phase_b_s": statistics.median(phase_b),
        "min_phase_b_s": min(phase_b),
        "median_phase_a_s": statistics.median(phase_a),
        "posterior_peak_bytes": last["posterior_peak_bytes"],
        "alignment_peak_bytes": last["alignment_peak_bytes"],
        "backend": last["backend"],
        "passed": last["passed"],
        "max_err": last["max_err"],
        "loss": last["loss"],
        "M": last["M"],
        "times": times,
        "phase_b_times": phase_b,
    }


def main(argv: list[str]) -> int:
    torch.set_num_threads(1)
    paths = argv[1:] or [
        os.path.join(ROOT, "examples", "large_vocab_v64.json"),
        os.path.join(ROOT, "examples", "large_vocab_v8192.json"),
    ]
    warmup = int(os.environ.get("CTC_BENCH_WARMUP", "3"))
    repeats = int(os.environ.get("CTC_BENCH_REPEATS", "11"))
    print(f"torch.threads={torch.get_num_threads()} warmup={warmup} repeats={repeats}\n")

    for path in paths:
        payload = _load(path)
        V = payload.get("vocab_size") or len(payload["head"]["weight"])
        print(f"== {os.path.basename(path)}  V={V}  T={sum(c['valid_frames'] for c in payload['chunks'])} "
              f"L={len(payload['targets'])} targets={payload['targets']}")
        old = bench(payload, legacy=True, warmup=warmup, repeats=repeats)
        new = bench(payload, legacy=False, warmup=warmup, repeats=repeats)
        speedup = old["median_phase_b_s"] / new["median_phase_b_s"] \
            if new["median_phase_b_s"] else float("inf")
        speedup_min = old["min_phase_b_s"] / new["min_phase_b_s"] \
            if new["min_phase_b_s"] else float("inf")
        print(f"  旧(稠密 g[T,V])  整请求 median={old['median_s']*1e3:9.3f} ms  "
              f"梯度阶段B median={old['median_phase_b_s']*1e3:9.3f} ms "
              f"min={old['min_phase_b_s']*1e3:8.3f} ms  "
              f"后验峰值={old['posterior_peak_bytes']:>12,} B  backend={old['backend']}")
        print(f"  新(C++稀疏聚合)  整请求 median={new['median_s']*1e3:9.3f} ms  "
              f"梯度阶段B median={new['median_phase_b_s']*1e3:9.3f} ms "
              f"min={new['min_phase_b_s']*1e3:8.3f} ms  "
              f"后验峰值={new['posterior_peak_bytes']:>12,} B  M={new['M']} backend={new['backend']}")
        print(f"  梯度阶段耗时中位数下降: {speedup:.2f}x（最小值口径 {speedup_min:.2f}x）；"
              f"新路径 passed={new['passed']} max_err={new['max_err']:.2e}；两路 loss 相同={old['loss'] == new['loss']}")
        print(f"  后验峰值口径：新路径仅 T_chunk*M（M<=L+1），不随词表 V 分配；"
              f"旧路径按 T_chunk*V 线性增长\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
