"""算子语义：CPU 后端、模拟加速端与 CPU 参考运行共用同一套 NumPy 实现，

保证混合执行（含回退）与全程 CPU 的数值结果逐位一致。
"""

from __future__ import annotations

import numpy as np

DTYPES = {
    "float32": np.dtype(np.float32),
    "float64": np.dtype(np.float64),
}

# 各算子需要的输入个数与是否为二元逐元素算子
ARITY = {
    "add": 2,
    "mul": 2,
    "relu": 1,
    "clamp": 1,
}


def as_tensor(values: list[float], dtype: np.dtype) -> np.ndarray:
    """把 JSON 一维列表转成指定 dtype 的一维 NumPy 数组。"""
    arr = np.asarray(values, dtype=dtype)
    if arr.ndim != 1:
        raise ValueError("only 1-D tensors are supported")
    return arr


def compute_op(
    op: str,
    arrays: list[np.ndarray],
    lo: float | None = None,
    hi: float | None = None,
) -> np.ndarray:
    """执行一个逐元素算子。所有输入数组必须等长且 dtype 一致。

    溢出/非法浮点只产生 Inf/NaN 而不抛警告：缺采窗口管线会在算子之后
    显式扫描“输入齐全位置的非有限结果”并上报输出名与采样序号。
    """
    with np.errstate(over="ignore", invalid="ignore"):
        if op == "add":
            return arrays[0] + arrays[1]
        if op == "mul":
            return arrays[0] * arrays[1]
        if op == "relu":
            zero = arrays[0].dtype.type(0)
            return np.maximum(arrays[0], zero)
        if op == "clamp":
            if lo is None or hi is None:
                raise ValueError("clamp requires min and max")
            lo_arr = np.array(lo, dtype=arrays[0].dtype)
            hi_arr = np.array(hi, dtype=arrays[0].dtype)
            # 与 np.clip 等价，但显式保持 dtype，便于跨后端逐位比对
            return np.minimum(np.maximum(arrays[0], lo_arr), hi_arr)
    raise ValueError(f"unsupported op: {op}")
