"""混合执行引擎。

执行模型：

- 拓扑序逐个节点执行；每个逻辑张量有一个“规范持有者”（产出它的后端），
  以及按目标设备缓存的镜像；``ensure`` 在需要时跨端复制并记账，
  同一 ``(张量, 目标设备)`` 只复制一次。
- 放置计划来自 :mod:`app.planner`；运行中若模拟加速端抛出
  :class:`AcceleratorPartialWriteError`，则把故障节点及其全部下游
  标记为 CPU 回退分支：故障节点立即在 CPU 上补算（输入按需从加速端
  取回，复制计入 ``due_to_fault``），下游节点在主循环中改走 CPU；
  故障前已完成的无关分支结果原样保留、绝不重算。
- 另跑一遍独立的全程 CPU 参考实现并逐元素比对。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import numpy as np

from .backends import (
    AcceleratorPartialWriteError,
    CpuBackend,
    SimulatedAccelerator,
)
from .graph import GraphError, PreparedGraph
from .ops import DTYPES, compute_op
from .planner import plan_placement
from .schemas import (
    CopyBytesSummary,
    CopyRecord,
    CpuReference,
    ExecutionReport,
    FaultEvent,
    InferRequest,
    InferResponse,
    OpRecord,
    PlacementDecision,
)


@dataclass
class DeviceTensor:
    device: str  # "cpu" | "accel"
    array: np.ndarray


class HybridEngine:
    def __init__(self, req: InferRequest, prepared: PreparedGraph):
        self.req = req
        self.prepared = prepared
        self.dtype = DTYPES[req.options.dtype]
        self.itemsize = self.dtype.itemsize

        if req.options.fault is not None and req.options.fault.node not in prepared.by_id:
            raise GraphError(
                f"options.fault.node 引用了不存在的节点 {req.options.fault.node!r}"
            )

        self.cpu_backend = CpuBackend()
        self.accel_backend = SimulatedAccelerator(
            dtype=self.dtype, fault=req.options.fault
        )
        self.plan = plan_placement(
            prepared, self.dtype, req.options.placement
        )

        # 逻辑张量 -> 规范结果（生产端）
        self.canon: dict[str, DeviceTensor] = {}
        # 逻辑张量 -> {目标设备: 镜像数组}
        self.mirrors: dict[str, dict[str, np.ndarray]] = {}

        self.copies: list[CopyRecord] = []
        self.cpu_ops: list[OpRecord] = []
        self.accel_ops: list[OpRecord] = []
        self.failed_attempts: list[OpRecord] = []

        self.fallback_nodes: set[str] = set()
        self.fault_event: FaultEvent | None = None
        self.notes: list[str] = []
        self.completed: set[str] = set()

        # 请求自带张量初始位于 CPU 主机内存
        for name, values in req.inputs.items():
            self.canon[name] = DeviceTensor(
                "cpu", np.asarray(values, dtype=self.dtype)
            )

        if req.options.fault is not None:
            fnode = req.options.fault.node
            if self.plan.assignment.get(fnode) != "accel":
                self.notes.append(
                    f"故障注入目标 {fnode} 的计划设备为 "
                    f"{self.plan.assignment.get(fnode)}（{self.plan.reasons.get(fnode)}）；"
                    "该节点不会在加速端执行，因此本次没有触发部分写入故障。"
                )

    # ---------------- 跨端复制与镜像 ----------------

    def ensure(
        self,
        tensor_id: str,
        target_device: str,
        reason: str,
        due_to_fault: bool = False,
    ) -> np.ndarray:
        mirrors = self.mirrors.setdefault(tensor_id, {})
        if target_device in mirrors:
            return mirrors[target_device]

        holder = self.canon[tensor_id]
        if holder.device == target_device:
            return holder.array

        # 真正发生一次跨端复制（NumPy 拷贝即模拟总线/驱动传输）
        dst = holder.array.copy()
        if holder.device == "cpu" and target_device == "accel":
            direction = "host_to_accel"
        else:
            direction = "accel_to_host"
        record = CopyRecord(
            seq=len(self.copies) + 1,
            tensor=tensor_id,
            direction=direction,
            bytes=int(dst.nbytes),
            elements=int(dst.shape[0]),
            reason=reason,
            due_to_fault=due_to_fault,
        )
        self.copies.append(record)
        mirrors[target_device] = dst
        return dst

    # ---------------- 节点执行 ----------------

    def _op_record(
        self,
        node_id: str,
        op: str,
        device: str,
        status: str,
        recovered: bool,
        detail: str | None = None,
    ) -> OpRecord:
        n = self.prepared.output_len[node_id]
        return OpRecord(
            node=node_id,
            op=op,
            device=device,  # type: ignore[arg-type]
            elements=n,
            output_bytes=n * self.itemsize,
            status=status,  # type: ignore[arg-type]
            recovered_from_fault=recovered,
            detail=detail,
        )

    def run_cpu_node(self, node, recovered: bool = False) -> np.ndarray:
        due = node.id in self.fallback_nodes
        arrays = [
            self.ensure(
                ref,
                "cpu",
                reason=f"CPU 执行 {node.id}({node.op.value})，准备输入 {ref}",
                due_to_fault=due,
            )
            for ref in node.inputs
        ]
        out = self.cpu_backend.run(node, arrays)
        self.canon[node.id] = DeviceTensor("cpu", out)
        self.cpu_ops.append(
            self._op_record(
                node.id,
                node.op.value,
                "cpu",
                "recovered_cpu" if recovered else "ok",
                recovered,
                detail="加速端部分写入故障后，由 CPU 补算" if recovered else None,
            )
        )
        self.completed.add(node.id)
        return out

    def _handle_partial_fault(
        self, node, exc: AcceleratorPartialWriteError
    ) -> None:
        self.failed_attempts.append(
            self._op_record(
                node.id,
                node.op.value,
                "accel",
                "failed_partial",
                False,
                detail=(
                    f"仅写入 {exc.written_elements}/{exc.total_elements} 个元素后报错："
                    f"{exc}"
                ),
            )
        )

        # 故障节点 + 全部下游进入 CPU 回退分支
        self.fallback_nodes.add(node.id)
        self.fallback_nodes.update(self.prepared.descendants[node.id])

        # 故障前已成功完成的节点结果全部保留（含无关分支）
        preserved = [
            nid for nid in self.prepared.topo_order if nid in self.completed
        ]

        self.fault_event = FaultEvent(
            node=node.id,
            op=node.op.value,
            attempted_device="accel",
            written_elements=exc.written_elements,
            total_elements=exc.total_elements,
            partial_write_bytes=exc.written_elements * self.itemsize,
            error=str(exc),
            fallback_device="cpu",
            recomputed_nodes=[node.id],
            preserved_nodes=preserved,
            fallback_copy_seqs=[],
        )

        # 故障节点立即改用 CPU 完成（输入从各自所在端取回，复制记账）
        self.run_cpu_node(node, recovered=True)

    def run_accel_node(self, node) -> None:
        arrays = [
            self.ensure(
                ref,
                "accel",
                reason=f"加速端执行 {node.id}({node.op.value})，准备输入 {ref}",
            )
            for ref in node.inputs
        ]
        try:
            out = self.accel_backend.run(node, arrays, tensor_id=node.id)
        except AcceleratorPartialWriteError as exc:
            self._handle_partial_fault(node, exc)
            return
        self.canon[node.id] = DeviceTensor("accel", out)
        self.accel_ops.append(self._op_record(node.id, node.op.value, "accel", "ok", False))
        self.completed.add(node.id)

    # ---------------- 主流程 ----------------

    def run(self) -> dict[str, np.ndarray]:
        for nid in self.prepared.topo_order:
            if nid in self.completed:
                continue  # 故障节点已在异常处理中由 CPU 补算
            node = self.prepared.by_id[nid]
            if nid in self.fallback_nodes:
                self.run_cpu_node(node, recovered=True)
            elif self.plan.assignment[nid] == "accel":
                self.run_accel_node(node)
            else:
                self.run_cpu_node(node, recovered=False)

        if self.fault_event is not None:
            self.fault_event.recomputed_nodes = [
                rec.node for rec in self.cpu_ops if rec.recovered_from_fault
            ]
            self.fault_event.fallback_copy_seqs = [
                c.seq for c in self.copies if c.due_to_fault
            ]

        return {out: self.canon[out].array for out in self.prepared.outputs}


def run_cpu_reference(
    req: InferRequest, prepared: PreparedGraph
) -> dict[str, np.ndarray]:
    """独立的全程 CPU 参考执行：全新数组，按拓扑序计算。"""
    dtype = DTYPES[req.options.dtype]
    values: dict[str, np.ndarray] = {
        name: np.asarray(raw, dtype=dtype) for name, raw in req.inputs.items()
    }
    for nid in prepared.topo_order:
        node = prepared.by_id[nid]
        arrays = [values[ref] for ref in node.inputs]
        values[nid] = compute_op(node.op.value, arrays, lo=node.min, hi=node.max)
    return {out: values[out] for out in prepared.outputs}


def compare_results(
    actual: dict[str, np.ndarray], reference: dict[str, np.ndarray]
) -> tuple[bool, bool, float]:
    exact = True
    max_abs_diff = 0.0
    for key, ref_arr in reference.items():
        act_arr = actual[key]
        if act_arr.dtype != ref_arr.dtype or not np.array_equal(act_arr, ref_arr):
            exact = False
        diff = np.abs(
            act_arr.astype(np.float64) - ref_arr.astype(np.float64)
        )
        if diff.size:
            max_abs_diff = max(max_abs_diff, float(diff.max()))
    allclose = all(
        np.allclose(actual[k], reference[k], rtol=1e-6, atol=1e-7)
        for k in reference
    )
    return exact, allclose, max_abs_diff


def run_inference(req: InferRequest, prepared: PreparedGraph) -> InferResponse:
    engine = HybridEngine(req, prepared)
    actual_arrays = engine.run()

    cpu_reference: CpuReference | None = None
    if req.options.include_cpu_reference:
        ref_arrays = run_cpu_reference(req, prepared)
        exact, allclose, max_diff = compare_results(actual_arrays, ref_arrays)
        cpu_reference = CpuReference(
            results={k: v.tolist() for k, v in ref_arrays.items()},
            exact_match=exact,
            allclose=allclose,
            max_abs_diff=max_diff,
            dtype=req.options.dtype,
        )

    h2d = sum(c.bytes for c in engine.copies if c.direction == "host_to_accel")
    d2h = sum(c.bytes for c in engine.copies if c.direction == "accel_to_host")
    summary = CopyBytesSummary(
        host_to_accel=h2d, accel_to_host=d2h, total=h2d + d2h
    )

    placement = [
        PlacementDecision(
            node=nid,
            op=prepared.by_id[nid].op.value,
            planned_device=engine.plan.assignment[nid],  # type: ignore[arg-type]
            reason=engine.plan.reasons[nid],
            pinned=engine.plan.pinned.get(nid, False),
        )
        for nid in prepared.topo_order
    ]

    if engine.fault_event is not None:
        preserved_top = list(engine.fault_event.preserved_nodes)
        message = (
            f"混合执行完成并触发中途回退：加速端在节点 {engine.fault_event.node} "
            f"仅写入 {engine.fault_event.written_elements}/"
            f"{engine.fault_event.total_elements} 个元素后报错，"
            f"已将 {', '.join(engine.fault_event.recomputed_nodes)} 改由 CPU 完成；"
            f"保留分支结果 {len(engine.fault_event.preserved_nodes)} 个节点；"
            f"CPU 成功算子 {len(engine.cpu_ops)} 个、加速端成功算子 "
            f"{len(engine.accel_ops)} 个；跨端复制 {summary.total} 字节；"
            f"与全程 CPU 逐位一致={cpu_reference.exact_match if cpu_reference else 'n/a'}。"
        )
    else:
        message = (
            f"混合执行完成：CPU 实际执行 {len(engine.cpu_ops)} 个算子"
            f"（含 clamp），模拟加速端实际执行 {len(engine.accel_ops)} 个算子；"
            f"跨端复制合计 {summary.total} 字节"
            f"（H2D {h2d} / D2H {d2h}）；"
            f"与全程 CPU 逐位一致={cpu_reference.exact_match if cpu_reference else 'n/a'}。"
        )

    report = ExecutionReport(
        order=prepared.topo_order,
        placement=placement,
        cpu_ops=engine.cpu_ops,
        accel_ops=engine.accel_ops,
        failed_accel_attempts=engine.failed_attempts,
        copies=engine.copies,
        copy_bytes=summary,
        fault=engine.fault_event,
        preserved_nodes=preserved_top if engine.fault_event else [
            rec.node for rec in engine.cpu_ops + engine.accel_ops
        ],
        notes=engine.notes,
    )

    return InferResponse(
        request_id=uuid.uuid4().hex[:12],
        message=message,
        dtype=req.options.dtype,
        results={k: v.tolist() for k, v in actual_arrays.items()},
        execution=report,
        cpu_reference=cpu_reference,
    )
