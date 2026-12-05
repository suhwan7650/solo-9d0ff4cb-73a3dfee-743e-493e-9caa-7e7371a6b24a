"""图的解析、校验、确定性拓扑排序与下游集合计算。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .ops import ARITY, DTYPES
from .schemas import InferRequest, NodeSpec


class GraphError(ValueError):
    """图定义非法（引用不存在、环、形状/参数不匹配等），映射为 HTTP 400。"""


@dataclass
class PreparedGraph:
    nodes: list[NodeSpec]
    by_id: dict[str, NodeSpec]
    topo_order: list[str]
    outputs: list[str]
    # 节点 -> 所有直接/间接下游节点 id（不含自身）
    descendants: dict[str, set[str]] = field(default_factory=dict)
    # 每个节点输出的一维长度（校验后已知）
    output_len: dict[str, int] = field(default_factory=dict)
    input_len: dict[str, int] = field(default_factory=dict)


def _finite_number(v: float) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(float(v))


def prepare_graph(req: InferRequest) -> PreparedGraph:
    graph = req.graph
    dtype = DTYPES[req.options.dtype]

    # ---- 输入张量基础校验 ----
    input_len: dict[str, int] = {}
    for name, values in req.inputs.items():
        if not name:
            raise GraphError("输入张量名不能为空")
        if not isinstance(values, list) or len(values) == 0:
            raise GraphError(f"输入张量 {name!r} 必须是非空一维数组")
        for i, v in enumerate(values):
            if not _finite_number(v):
                raise GraphError(f"输入张量 {name!r} 第 {i} 个元素不是有限数值: {v!r}")
        input_len[name] = len(values)

    # ---- 节点 id 唯一、且不得与输入名冲突 ----
    by_id: dict[str, NodeSpec] = {}
    for node in graph.nodes:
        if node.id in by_id:
            raise GraphError(f"节点 id 重复: {node.id!r}")
        if node.id in req.inputs:
            raise GraphError(
                f"节点 id {node.id!r} 与输入张量同名；引用无法区分，请改名"
            )
        by_id[node.id] = node

    if not graph.nodes:
        raise GraphError("graph.nodes 至少包含一个节点")

    # ---- 每个节点的 arity / clamp 参数 / 引用合法性 / 长度推导 ----
    output_len: dict[str, int] = {}
    # 先做一轮引用与参数检查；长度在拓扑序中推导
    for node in graph.nodes:
        expected_arity = ARITY[node.op.value]
        if len(node.inputs) != expected_arity:
            raise GraphError(
                f"节点 {node.id!r} 的算子 {node.op.value} 需要 {expected_arity} 个输入，"
                f"实际给出 {len(node.inputs)} 个"
            )
        if node.op.value == "clamp":
            if node.min is None or node.max is None:
                raise GraphError(f"clamp 节点 {node.id!r} 必须同时提供 min 和 max")
            if not (math.isfinite(node.min) and math.isfinite(node.max)):
                raise GraphError(f"clamp 节点 {node.id!r} 的 min/max 必须是有限数")
            if node.min > node.max:
                raise GraphError(
                    f"clamp 节点 {node.id!r} 的 min({node.min}) 不能大于 max({node.max})"
                )
        if node.device == "accel" and node.op.value == "clamp":
            raise GraphError(
                f"clamp 节点 {node.id!r} 显式指定 device=accel，但模拟加速端不支持 clamp；"
                "请使用 auto 或 cpu"
            )
        for ref in node.inputs:
            if ref not in req.inputs and ref not in by_id:
                raise GraphError(
                    f"节点 {node.id!r} 引用了不存在的张量/节点 {ref!r}"
                )

    # ---- 拓扑排序（Kahn，按 nodes 列表下标稳定选择，便于分支顺序确定）----
    index_of = {node.id: i for i, node in enumerate(graph.nodes)}
    # 节点 -> 依赖的节点（仅节点-节点边）
    deps: dict[str, set[str]] = {n.id: set() for n in graph.nodes}
    dependents: dict[str, list[str]] = {n.id: [] for n in graph.nodes}
    for node in graph.nodes:
        for ref in node.inputs:
            if ref in by_id:
                deps[node.id].add(ref)
                dependents[ref].append(node.id)

    remaining = {n.id: len(deps[n.id]) for n in graph.nodes}
    ready = [nid for nid, d in remaining.items() if d == 0]
    order: list[str] = []
    while ready:
        # 每次取在原始 nodes 列表中最靠前的就绪节点，保证同样的图得到确定顺序
        ready.sort(key=lambda nid: index_of[nid])
        nid = ready.pop(0)
        order.append(nid)
        for child in dependents[nid]:
            remaining[child] -= 1
            if remaining[child] == 0:
                ready.append(child)

    if len(order) != len(graph.nodes):
        cycle_nodes = [nid for nid in by_id if remaining[nid] > 0]
        raise GraphError(f"计算图存在环，涉及节点: {', '.join(sorted(cycle_nodes))}")

    # ---- 按拓扑序推导输出长度并校验二元算子等长 ----
    def ref_len(ref: str) -> int:
        if ref in input_len:
            return input_len[ref]
        return output_len[ref]

    for nid in order:
        node = by_id[nid]
        lengths = [ref_len(ref) for ref in node.inputs]
        if node.op.value in ("add", "mul"):
            if lengths[0] != lengths[1]:
                raise GraphError(
                    f"节点 {nid!r} 的两个输入长度不一致: "
                    f"{node.inputs[0]} 长度 {lengths[0]}，"
                    f"{node.inputs[1]} 长度 {lengths[1]}（逐元素运算要求等长）"
                )
            output_len[nid] = lengths[0]
        else:
            output_len[nid] = lengths[0]
        if output_len[nid] <= 0:
            raise GraphError(f"节点 {nid!r} 输出长度必须为正")

    # ---- 输出引用 ----
    if len(set(graph.outputs)) != len(graph.outputs):
        raise GraphError("graph.outputs 存在重复节点")
    for out in graph.outputs:
        if out not in by_id:
            raise GraphError(f"outputs 引用了不存在的节点 {out!r}")

    # ---- 传递下游集合 ----
    descendants: dict[str, set[str]] = {nid: set() for nid in by_id}
    for nid in reversed(order):
        for child in dependents[nid]:
            descendants[nid].add(child)
            descendants[nid].update(descendants[child])

    # dtype 仅用于校验可解析；真正转换在引擎中
    _ = dtype
    return PreparedGraph(
        nodes=graph.nodes,
        by_id=by_id,
        topo_order=order,
        descendants=descendants,
        outputs=list(graph.outputs),
        output_len=output_len,
        input_len=input_len,
    )
