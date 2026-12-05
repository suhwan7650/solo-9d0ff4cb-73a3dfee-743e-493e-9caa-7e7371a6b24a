"""执行后端。

- :class:`CpuBackend`：直接用 NumPy 在主机内存计算，clamp 的唯一执行端，
  也承担故障后的回退计算。
- :class:`SimulatedAccelerator`：用 NumPy 模拟的加速端。它维护“设备显存”
  缓冲，支持 add/mul/relu（clamp 由放置策略硬性排除）；可按故障注入配置
  在只写入部分输出后抛出 :class:`AcceleratorPartialWriteError`，
  故障对象携带已写入的部分缓冲与写入元素数。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ops import compute_op
from .schemas import FaultSpec, NodeSpec


class AcceleratorPartialWriteError(RuntimeError):
    """加速端内核在部分输出落盘后中止。"""

    def __init__(
        self,
        node_id: str,
        written_elements: int,
        total_elements: int,
        partial_buffer: np.ndarray,
        message: str,
    ):
        super().__init__(message)
        self.node_id = node_id
        self.written_elements = written_elements
        self.total_elements = total_elements
        self.partial_buffer = partial_buffer


class CpuBackend:
    name = "cpu"

    def run(self, node: NodeSpec, arrays: list[np.ndarray]) -> np.ndarray:
        return compute_op(
            node.op.value,
            arrays,
            lo=node.min,
            hi=node.max,
        )


@dataclass
class SimulatedAccelerator:
    dtype: np.dtype
    fault: FaultSpec | None = None
    name: str = "sim-accel"

    def __post_init__(self) -> None:
        # 模拟加速端的设备内存：逻辑张量 id -> 设备上的 ndarray 缓冲
        self.memory: dict[str, np.ndarray] = {}

    def _kernel_output(self, node: NodeSpec, arrays: list[np.ndarray]) -> np.ndarray:
        return compute_op(node.op.value, arrays, lo=node.min, hi=node.max)

    def run(self, node: NodeSpec, arrays: list[np.ndarray], tensor_id: str) -> np.ndarray:
        n = arrays[0].shape[0]
        # 为输出分配一块设备缓冲（模拟加速器显存）
        device_out = np.empty(n, dtype=self.dtype)

        fault = self.fault
        if fault is not None and fault.node == node.id:
            if fault.partial_elements is None:
                written = max(1, (n + 1) // 2)  # 默认写入约一半
            else:
                written = max(0, min(fault.partial_elements, n))

            full = self._kernel_output(node, arrays)
            # 模拟内核只提交了前 written 个元素，其余输出未完成
            device_out[:written] = full[:written]
            # 部分写入的缓冲留在设备内存中（引擎不会使用它）
            self.memory[tensor_id] = device_out
            raise AcceleratorPartialWriteError(
                node_id=node.id,
                written_elements=written,
                total_elements=n,
                partial_buffer=device_out,
                message=fault.error,
            )

        result = self._kernel_output(node, arrays)
        # 结果落在设备内存
        self.memory[tensor_id] = result
        return result
