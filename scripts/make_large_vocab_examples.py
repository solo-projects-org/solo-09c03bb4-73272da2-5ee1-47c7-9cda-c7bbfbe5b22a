#!/usr/bin/env python3
"""生成固定种子的 64 类与 8192 词表核对请求（同特征/同切块/同转写）。

两份请求严格共享：
  - 相同的有效特征（同一生成种子、同一 D、同一逐块帧数与补齐帧）；
  - 相同的切块位置（chunk 数、每块 rows/valid_frames 完全一致）；
  - 相同的转写（targets，含跨块重字 [5, 5, 2, 5]，重字 5,5 跨块 0/1 边界）；
  - 同一组线性声学头的“共享部分”：头按同种子生成，64 类请求的 W/b 是
    8192 类请求 W/b 的前 64 行（前 64 个类别的参数逐项相同）。

输出：
  examples/large_vocab_v64.json
  examples/large_vocab_v8192.json
用法：
  python scripts/make_large_vocab_examples.py
"""
from __future__ import annotations

import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX_DIR = os.path.join(ROOT, "examples")

SEED = 20261209
FEATURE_SEED = 31415
D = 16
# 切块：4 块；块 0/1 边界处承接重字 5->5；每块均带块尾补齐帧
ROWS = [12, 10, 10, 12]
VALID = [10, 8, 9, 10]
TARGETS = [5, 5, 2, 5]          # 跨块重字 + 重复出现标签
VOCABS = (64, 8192)
W_SCALE = 0.35
B_SCALE = 0.15


def make_features() -> list[dict]:
    g = torch.Generator(device="cpu").manual_seed(FEATURE_SEED)
    chunks = []
    for ci, (rows, valid) in enumerate(zip(ROWS, VALID)):
        feats = torch.randn(rows, D, generator=g, dtype=torch.float64)
        feats[valid:] = 0.0  # 块尾补齐置零（接口按 valid_frames 跳过，值不影响结果）
        chunks.append({
            "name": f"chunk-{ci} ({rows} rows, {valid} valid, {rows - valid} tail-padding)",
            "features": feats.tolist(),
            "valid_frames": valid,
        })
    return chunks


def make_heads() -> dict[int, dict]:
    """同种子一次性生成最大词表的头，再按前缀切片。

    直接对不同 V 调用 randn(V) 在 CPU 上可能走不同内核取数序列，
    因此统一在 max(VOCABS) 上生成，小词表取前 V 行，保证逐项相同。
    """
    g = torch.Generator(device="cpu").manual_seed(SEED)
    V_max = max(VOCABS)
    W_all = torch.randn(V_max, D, generator=g, dtype=torch.float64) * W_SCALE
    b_all = torch.randn(V_max, generator=g, dtype=torch.float64) * B_SCALE
    return {V: {"weight": W_all[:V].tolist(), "bias": b_all[:V].tolist()}
            for V in VOCABS}


def main() -> int:
    os.makedirs(EX_DIR, exist_ok=True)
    chunks = make_features()
    heads = make_heads()
    for V in VOCABS:
        req = {
            "description": (
                f"固定种子大词表核对请求（V={V}）：与 V={[v for v in VOCABS if v != V][0]} "
                "请求共享相同有效特征、切块与转写 targets=[5,5,2,5]（重字 5,5 跨块 0/1 "
                "边界，含块尾补齐帧）；声学头同种子生成，小词表参数为大词表前序行。"
                "用于核对后验聚合热路径的峰值字节是否与词表 V 解耦。"
            ),
            "blank": 0,
            "precision": "float64",
            "tolerance": 1e-6,
            "seed": SEED,
            "vocab_size": V,
            "targets": TARGETS,
            "head": heads[V],
            "chunks": [dict(c) for c in chunks],
        }
        path = os.path.join(EX_DIR, f"large_vocab_v{V}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(req, f, ensure_ascii=False)
        print(f"wrote {path} ({os.path.getsize(path)} bytes)")

    # 一致性自检：特征/切块/转写逐项相同
    a = json.load(open(os.path.join(EX_DIR, "large_vocab_v64.json"), encoding="utf-8"))
    b = json.load(open(os.path.join(EX_DIR, "large_vocab_v8192.json"), encoding="utf-8"))
    assert a["chunks"] == b["chunks"], "两份请求的特征/切块必须完全相同"
    assert a["targets"] == b["targets"] == TARGETS
    assert a["head"]["weight"][:64] == b["head"]["weight"][:64]
    assert a["head"]["bias"][:64] == b["head"]["bias"][:64]
    print("consistency check ok: features/chunks/targets identical; W64/b64 是 V8192 的前 64 行")
    return 0


if __name__ == "__main__":
    sys.exit(main())
