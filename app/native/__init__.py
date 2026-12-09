"""C++ 后验聚合热路径的 ctypes 绑定与纯 torch 回退。

- 主路径：加载 ``app/native/libctc_native.so``（由 ``build.sh`` 编译），
  在 C++ 内完成展开状态上的后验聚合，输出尺寸只与展开标签长度 U 有关、
  与词表 V 无关的两张表：
    * ``coef``  (T, M) float64/float32：去重标签上的后验（非负）；
    * ``labels`` (M,)    int64：每一列对应的标签 id，M <= L+1。
- 回退路径：库缺失时使用等价的纯 torch 聚合（输出形状/语义完全相同），
  保证未编译环境（如只读镜像、本机无编译器）仍可运行与对账。

调用方用 ``(coef * logp_chunk[:, labels]).sum()`` 构造代理标量，
与旧稠密实现 ``(g * logp_chunk).sum()``（g=-coef 按 V 展开）数学等价。
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from typing import Optional

import torch

logger = logging.getLogger("ctc_chunk.native")

_NATIVE_DIR = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = os.path.join(_NATIVE_DIR, "libctc_native.so")

_lib_lock = threading.Lock()
_lib: Optional[ctypes.CDLL] = None
_load_attempted = False
_fallback_warned = False


class NativeAggregationError(RuntimeError):
    """C++ 聚合返回参数/运行错误。"""


def _load_library() -> Optional[ctypes.CDLL]:
    global _lib, _load_attempted, _fallback_warned
    with _lib_lock:
        if _lib is not None:
            return _lib
        if _load_attempted:
            return None
        _load_attempted = True
        if not os.path.exists(_LIB_PATH):
            logger.warning("未找到 C++ 热路径 %s，回退到纯 torch 聚合（运行 app/native/build.sh 编译）",
                           _LIB_PATH)
            _fallback_warned = True
            return None
        try:
            lib = ctypes.CDLL(_LIB_PATH)
            fn = lib.ctc_aggregate_posteriors
            fn.restype = ctypes.c_int
            fn.argtypes = [
                ctypes.c_int64,                # T
                ctypes.c_int64,                # U
                ctypes.c_void_p,               # A
                ctypes.c_void_p,               # D
                ctypes.c_void_p,               # z
                ctypes.c_double,               # log_z（double；fp32 输入在调用处转换）
                ctypes.c_void_p,               # coef_out
                ctypes.c_void_p,               # labels_out
                ctypes.POINTER(ctypes.c_int64),  # M_out
            ]
            _lib = lib
            logger.info("已加载 C++ 后验聚合热路径 %s", _LIB_PATH)
            return lib
        except OSError as exc:  # pragma: no cover - 环境相关
            logger.warning("加载 %s 失败（%s），回退纯 torch 聚合", _LIB_PATH, exc)
            _fallback_warned = True
            return None


def native_available() -> bool:
    """C++ 共享库是否可用（触发一次惰性加载）。"""
    return _load_library() is not None


def backend_name(dtype: Optional[torch.dtype] = None) -> str:
    """当前请求实际使用的聚合后端。

    float64 且共享库可用时走 C++；库缺失或 float32 走纯 torch 回退
    （C++ 内核按 double 计算，fp32 请求直接用同语义 torch 实现）。
    """
    if _load_library() is None:
        return "torch_fallback"
    if dtype is not None and dtype != torch.float64:
        return "torch_fallback_fp32"
    return "cpp_ctypes"


def aggregate_posteriors(A: torch.Tensor, D: torch.Tensor,
                         z: list[int], log_z: torch.Tensor
                         ) -> tuple[torch.Tensor, torch.Tensor]:
    """把逐状态后验聚合为去重标签上的后验系数。

    参数
    ----
    A, D : (T, U) 同 dtype 的前向/后向对数表
    z    : 长度 U 的展开标签序列
    log_z: 标量归一化常数

    返回
    ----
    coef   : (T, M) 与 A 同 dtype，非负，每行在去重标签上求和约为 1
    labels : (M,) int64，coef 列 j 对应标签 labels[j]；M <= L+1，与 V 无关
    """
    if A.ndim != 2 or D.shape != A.shape:
        raise NativeAggregationError(f"A/D 形状不一致: {tuple(A.shape)} vs {tuple(D.shape)}")
    T, U = A.shape
    if len(z) != U:
        raise NativeAggregationError(f"z 长度 {len(z)} 与 U={U} 不一致")

    # 去重标签（保持首次出现顺序）
    uniq: list[int] = []
    seen: set[int] = set()
    for lab in z:
        if lab not in seen:
            seen.add(lab)
            uniq.append(int(lab))
    M = len(uniq)
    labels = torch.tensor(uniq, dtype=torch.long)
    coef = torch.empty((T, M), dtype=A.dtype)

    lib = _load_library()
    if lib is None or A.dtype != torch.float64:
        # 纯 torch 回退（同时覆盖 float32：C++ 内核按 double 计算）
        return torch_aggregate_posteriors(A, D, z, log_z)

    z_t = torch.tensor(z, dtype=torch.long)
    A64 = A.contiguous().double()
    D64 = D.contiguous().double()
    coef64 = torch.empty((T, M), dtype=torch.float64)
    labels_buf = torch.empty((M,), dtype=torch.long)
    m_out = ctypes.c_int64(-1)
    rc = lib.ctc_aggregate_posteriors(
        ctypes.c_int64(int(T)),
        ctypes.c_int64(int(U)),
        ctypes.c_void_p(A64.data_ptr()),
        ctypes.c_void_p(D64.data_ptr()),
        ctypes.c_void_p(z_t.data_ptr()),
        ctypes.c_double(float(log_z.double().item())),
        ctypes.c_void_p(coef64.data_ptr()),
        ctypes.c_void_p(labels_buf.data_ptr()),
        ctypes.byref(m_out),
    )
    if rc != 0 or m_out.value != M:
        raise NativeAggregationError(
            f"C++ ctc_aggregate_posteriors 失败 rc={rc} M_out={m_out.value} M={M}")
    if not torch.equal(labels_buf, labels):
        # 理论上不可能（同一 z、同一顺序）；保护对账一致性
        raise NativeAggregationError("C++ 输出标签列与 torch 去重结果不一致")
    return coef64.to(A.dtype), labels


def torch_aggregate_posteriors(A: torch.Tensor, D: torch.Tensor,
                               z: list[int], log_z: torch.Tensor
                               ) -> tuple[torch.Tensor, torch.Tensor]:
    """纯 torch 参考聚合（回退/对账用），输出与 :func:`aggregate_posteriors` 同构。"""
    T, U = A.shape
    uniq: list[int] = []
    seen: set[int] = set()
    for lab in z:
        if lab not in seen:
            seen.add(lab)
            uniq.append(int(lab))
    labels = torch.tensor(uniq, dtype=torch.long)
    log_gamma_state = A + D - log_z                     # (T, U)
    cols = []
    for lab in uniq:
        us = [u for u, zz in enumerate(z) if zz == lab]
        cols.append(torch.logsumexp(log_gamma_state[:, us], dim=1))
    log_coef = torch.stack(cols, dim=1)                # (T, M)
    coef = torch.where(torch.isinf(log_coef),
                       torch.zeros_like(log_coef), torch.exp(log_coef))
    return coef.to(A.dtype), labels
