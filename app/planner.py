"""放置策略。

策略层次（确定性、可解释）：

1. **硬约束**：``clamp`` 加速器不支持，一律 CPU；请求中显式 ``device``
   提示被尊重（clamp 显式 accel 已在图校验阶段拒绝）。
2. **clamp 邻域亲和**：与 clamp 节点直接相连（作为其输入或输出消费者）
   的 auto 节点优先留在 CPU —— 这正是“限幅由 CPU 执行，邻近算子也可以
   留在 CPU，减少跨端复制”的落地规则。
3. **剩余自由节点**：在小规模图上枚举全部设备分配，用
   “算子计算代价 + 跨端复制代价”的成本模型取最优；自由节点过多时
   退化为确定性坐标下降。

复制记账口径与引擎实际传输一致：每个逻辑张量在每个目标设备上最多
复制一次（镜像缓存），成本模型按同一口径估算。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .graph import PreparedGraph
from .schemas import OpName


# 以“CPU 上处理一个元素的代价”为 1 的相对计算速率（模拟加速端更快）
COMPUTE_RATE: dict[str, dict[str, float]] = {
    "cpu": {"add": 1.0, "mul": 1.0, "relu": 0.6, "clamp": 1.5},
    "accel": {"add": 0.18, "mul": 0.18, "relu": 0.12, "clamp": 0.0},
}

# 每复制一个元素的代价（相对 CPU 逐元素算子）。
# 取值让“独立的较长加速链”在摊销首次上传后仍更优，而短而贴近 clamp
# 的分支被邻域规则留在 CPU。
COPY_RATE = 0.5

ENUM_LIMIT = 16


@dataclass
class PlacementPlan:
    assignment: dict[str, str]
    reasons: dict[str, str]
    pinned: dict[str, bool] = field(default_factory=dict)
    estimated_cost: float = 0.0
    estimated_copy_bytes: int = 0


def _evaluate(prepared: PreparedGraph, assignment: dict[str, str], itemsize: int):
    """返回 (估计总成本, 估计复制字节数, 复制元素数)。"""
    producer_device: dict[str, str] = {name: "cpu" for name in prepared.input_len}
    for nid, dev in assignment.items():
        producer_device[nid] = dev

    consumers: dict[str, set[str]] = {}
    for node in prepared.nodes:
        dev = assignment[node.id]
        for ref in node.inputs:
            consumers.setdefault(ref, set()).add(dev)

    cost = 0.0
    for node in prepared.nodes:
        rate = COMPUTE_RATE[assignment[node.id]][node.op.value]
        cost += rate * prepared.output_len[node.id]

    copy_bytes = 0
    copy_elements = 0
    for tid, devs in consumers.items():
        pdev = producer_device[tid]
        length = prepared.input_len.get(tid, prepared.output_len.get(tid, 0))
        for dev in devs:
            if dev != pdev:
                copy_elements += length
                copy_bytes += length * itemsize
                cost += COPY_RATE * length
    return cost, copy_bytes, copy_elements


def _enumerate(prepared: PreparedGraph, fixed: dict[str, str], free: list[str], itemsize: int):
    """枚举自由节点分配，返回 (best_assignment, best_cost, best_bytes)。"""
    best = None
    # 枚举顺序固定；同分时偏好复制字节更少、再偏好 CPU（编码 0）
    for bits in product(("cpu", "accel"), repeat=len(free)):
        assignment = dict(fixed)
        assignment.update(dict(zip(free, bits)))
        cost, copy_bytes, _ = _evaluate(prepared, assignment, itemsize)
        key = (cost, copy_bytes, tuple(0 if d == "cpu" else 1 for d in bits))
        if best is None or key < best[0]:
            best = (key, assignment, cost, copy_bytes)
    assert best is not None
    return best[1], best[2], best[3]


def _coordinate_descent(
    prepared: PreparedGraph, fixed: dict[str, str], free: list[str], itemsize: int
):
    """自由节点过多时的确定性局部搜索：从全 CPU 出发逐节点翻转至不再改善。"""
    assignment = dict(fixed)
    assignment.update({nid: "cpu" for nid in free})
    order = sorted(free, key=lambda nid: prepared.topo_order.index(nid))
    cur_cost, cur_bytes, _ = _evaluate(prepared, assignment, itemsize)
    improved = True
    while improved:
        improved = False
        for nid in order:
            other = "accel" if assignment[nid] == "cpu" else "cpu"
            trial = dict(assignment)
            trial[nid] = other
            cost, bytes_, _ = _evaluate(prepared, trial, itemsize)
            if (cost, bytes_) < (cur_cost, cur_bytes):
                assignment, cur_cost, cur_bytes = trial, cost, bytes_
                improved = True
    return assignment, cur_cost, cur_bytes


def plan_placement(
    prepared: PreparedGraph, dtype: np.dtype, placement_mode: str
) -> PlacementPlan:
    itemsize = dtype.itemsize
    assignment: dict[str, str] = {}
    reasons: dict[str, str] = {}
    pinned: dict[str, bool] = {}

    if placement_mode == "cpu":
        for node in prepared.nodes:
            assignment[node.id] = "cpu"
            reasons[node.id] = "请求 options.placement=cpu：全程 CPU 执行"
            pinned[node.id] = False
        cost, bytes_, _ = _evaluate(prepared, assignment, itemsize)
        return PlacementPlan(assignment, reasons, pinned, cost, bytes_)

    # 1) 硬约束与显式提示
    for node in prepared.nodes:
        if node.op == OpName.clamp:
            assignment[node.id] = "cpu"
            reasons[node.id] = "clamp（限幅）不在模拟加速端支持的算子集内，固定由 CPU 执行"
            pinned[node.id] = True
        elif node.device == "cpu":
            assignment[node.id] = "cpu"
            reasons[node.id] = "请求显式指定 device=cpu"
            pinned[node.id] = True
        elif node.device == "accel":
            assignment[node.id] = "accel"
            reasons[node.id] = f"请求显式指定 device=accel（{node.op.value} 属于加速端支持算子）"
            pinned[node.id] = True

    # 2) clamp 直接邻域亲和（仅覆盖尚未被指定的 auto 节点）
    clamp_ids = [n.id for n in prepared.nodes if n.op == OpName.clamp]
    for cid in clamp_ids:
        neighbors: set[str] = set()
        clamp_node = prepared.by_id[cid]
        for ref in clamp_node.inputs:
            if ref in prepared.by_id:
                neighbors.add(ref)  # clamp 的前置节点
        for other in prepared.nodes:
            if cid in other.inputs:
                neighbors.add(other.id)  # clamp 的直接消费者
        for nid in sorted(neighbors):
            if nid not in assignment:
                assignment[nid] = "cpu"
                reasons[nid] = (
                    f"与 CPU 执行的 clamp 节点 {cid} 直接相邻，邻域亲和留在 CPU，"
                    "避免该张量跨端复制"
                )
                pinned[nid] = True

    # 3) 剩余自由节点的成本优化
    free = [n.id for n in prepared.nodes if n.id not in assignment]
    if free:
        if len(free) <= ENUM_LIMIT:
            best_assign, best_cost, best_bytes = _enumerate(
                prepared, assignment, free, itemsize
            )
        else:
            best_assign, best_cost, best_bytes = _coordinate_descent(
                prepared, assignment, free, itemsize
            )
        for nid in free:
            assignment[nid] = best_assign[nid]
            if best_assign[nid] == "accel":
                reasons[nid] = (
                    "成本模型择优：该算子在加速端的计算代价更低，且其输入复制可被"
                    "同链后续算子摊销，安排到模拟加速端"
                )
            else:
                reasons[nid] = "成本模型择优：留在 CPU 的总代价（计算+跨端复制）更低"
        total_cost, total_bytes, _ = _evaluate(prepared, assignment, itemsize)
    else:
        total_cost, total_bytes, _ = _evaluate(prepared, assignment, itemsize)

    return PlacementPlan(assignment, reasons, pinned, total_cost, total_bytes)
