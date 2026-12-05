"""缺采窗口推理引擎。

与 :mod:`app.engine` 的稠密执行共用同一套图校验、放置策略、算子语义与
加速端部分写入回退规则，区别仅在于执行对象是**按采样窗口排齐的带掩码张量**：

- 请求给出窗口 ``[start, start+length)`` 与每个通道实际收到的
  ``(seq, values)`` 稀疏上报；通道在窗口槽位 ``i = seq - start`` 上落值，
  其余槽位 ``valid=False``（漏采）。
- 每个逻辑张量携带 ``data[length]`` 与 ``valid[length]``；算子只在
  **全部输入在该槽位都有效**时给出结果，否则输出槽位为 null（掩码传播）。
- 若某槽位输入齐全但算子算出 NaN/Inf（如 float32 溢出），收集
  :class:`NonFiniteOccurrence`，请求结束后以 400 ``non_finite_result``
  报出**输出名与采样序号**；这类位置绝不会被当成缺采填 null。
- 跨端复制按“实际复制的载荷”记账：
  * 稀疏通道首次 H2D：复制收到的读数列（``k*itemsize``）+ 序号索引列
    （int64，``k*8``），加速端按索引散射成窗口缓冲；
  * 已对齐窗口张量跨端（含故障 D2H 回取）：复制值缓冲（``L*itemsize``）
    + 有效性掩码（bool，``L`` 字节）。
  每笔 ``CopyRecord.bytes = data_bytes + mask_bytes + index_bytes``，
  汇总同时给出三项明细。
- 加速端部分写入故障沿用原规则：故障节点 + 全部下游进 CPU 回退集，
  故障节点立即 CPU 补算，故障前已完成节点（含无关分支）保留不重算；
  最终空位与数值必须与独立的全程 CPU 缺采参考逐位一致。
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass

import numpy as np

from .backends import (
    AcceleratorPartialWriteError,
    CpuBackend,
    SimulatedAccelerator,
)
from .graph import GraphError, PreparedGraph, prepare_graph
from .ops import DTYPES, compute_op
from .planner import plan_placement
from .schemas import (
    CopyBytesSummary,
    CopyRecord,
    ExecutionReport,
    FaultEvent,
    InferRequest,
    NonFiniteOccurrence,
    OpRecord,
    PlacementDecision,
    WindowAlignment,
    WindowCpuReference,
    WindowInferRequest,
    WindowInferResponse,
    WindowEcho,
)


class WindowRequestError(ValueError):
    """缺采窗口请求/对齐非法（序号越界、重复、读数非有限等），映射 400。"""

    error_code = "window_error"


class NonFiniteResultError(WindowRequestError):
    """输入齐全但计算得到非有限结果；携带输出名 + 采样序号明细。"""

    error_code = "non_finite_result"

    def __init__(self, occurrences: list[NonFiniteOccurrence]):
        self.occurrences = occurrences
        targets = ", ".join(
            f"{o.output}@seq{o.seq}" for o in occurrences[:8]
        )
        more = f" 等 {len(occurrences)} 处" if len(occurrences) > 8 else ""
        super().__init__(
            f"以下输出在输入齐全的采样序号上算出非有限结果：{targets}{more}"
        )


@dataclass
class WindowTensor:
    """窗口对齐张量：``data`` 为定长值缓冲（无效槽位置 0 占位），``valid`` 为掩码。"""

    data: np.ndarray
    valid: np.ndarray


@dataclass
class BadSlot:
    node: str
    op: str
    window_index: int
    seq: int
    kind: str  # nan / inf / -inf


# ----------------------------- 窗口准备与对齐 -----------------------------


def prepare_window_graph(req: WindowInferRequest) -> PreparedGraph:
    """用等长 ``length`` 的占位稠密输入复用原图校验/拓扑/长度推导/放置。

    占位输入名即 ``channels`` 的键，因此图中对通道的引用、arity、等长
    （窗口槽位等长）、环、clamp 参数与输出引用全部走原校验管线。
    """
    length = req.window.length
    seed_inputs = {name: [0.0] * length for name in req.channels}
    dense_req = InferRequest(
        inputs=seed_inputs, graph=req.graph, options=req.options
    )
    return prepare_graph(dense_req)


def align_channels(
    req: WindowInferRequest,
) -> tuple[dict[str, WindowTensor], dict[str, np.ndarray]]:
    """把稀疏 ``(seq, values)`` 上报对齐为窗口定长张量与相对槽位索引列。

    返回 ``(channel_tensors, channel_relative_index)``；后者供稀疏 H2D
    复制记账使用（int64 槽位索引，按收到顺序）。
    """
    start = req.window.start
    length = req.window.length
    dtype = DTYPES[req.options.dtype]

    aligned: dict[str, WindowTensor] = {}
    index_cols: dict[str, np.ndarray] = {}

    for name, ch in req.channels.items():
        data = np.zeros(length, dtype=dtype)
        valid = np.zeros(length, dtype=bool)
        rel_idx = np.empty(len(ch.seq), dtype=np.int64)
        seen: set[int] = set()

        for k, (seq, value) in enumerate(zip(ch.seq, ch.values)):
            if seq in seen:
                raise WindowRequestError(
                    f"通道 {name!r} 收到重复的采样序号 {seq}（同一窗口内序号唯一）"
                )
            seen.add(seq)
            if not (start <= seq < start + length):
                raise WindowRequestError(
                    f"通道 {name!r} 的采样序号 {seq} 超出窗口范围 "
                    f"[{start}, {start + length - 1}]（窗口起始 {start}、长度 {length}）"
                )
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise WindowRequestError(
                    f"通道 {name!r} 序号 {seq} 的读数不是有限数值: {value!r}"
                )
            slot = seq - start
            data[slot] = value  # 按 options.dtype 落值
            valid[slot] = True
            rel_idx[k] = slot

        aligned[name] = WindowTensor(data=data, valid=valid)
        index_cols[name] = rel_idx

    return aligned, index_cols


def _scan_non_finite(
    node_id: str, op: str, start: int, data: np.ndarray, valid: np.ndarray
) -> list[BadSlot]:
    bad = np.where(valid & ~np.isfinite(data))[0]
    slots: list[BadSlot] = []
    for i in bad:
        v = data[i]
        if np.isnan(v):
            kind = "nan"
        elif v > 0:
            kind = "inf"
        else:
            kind = "-inf"
        slots.append(
            BadSlot(
                node=node_id,
                op=op,
                window_index=int(i),
                seq=int(start + i),
                kind=kind,
            )
        )
    return slots


def finalize_masked_output(
    node,
    input_wts: list[WindowTensor],
    raw_out: np.ndarray,
    start: int,
) -> tuple[WindowTensor, list[BadSlot]]:
    """按“所有输入同槽齐全才出结果”传播掩码，并扫描非有限结果。"""
    length = raw_out.shape[0]
    out_valid = np.ones(length, dtype=bool)
    for wt in input_wts:
        out_valid &= wt.valid

    # 无效槽位统一置 0 占位（这些槽不参与算子结果语义，也避免脏值）
    zero = raw_out.dtype.type(0)
    out_data = np.where(out_valid, raw_out, zero)
    out_data = out_data.astype(raw_out.dtype, copy=False)

    bad = _scan_non_finite(node.id, node.op.value, start, out_data, out_valid)
    return WindowTensor(data=out_data, valid=out_valid), bad


# ----------------------------- 混合执行引擎 -----------------------------


class WindowHybridEngine:
    def __init__(self, req: WindowInferRequest, prepared: PreparedGraph):
        self.req = req
        self.prepared = prepared
        self.start = req.window.start
        self.length = req.window.length
        self.dtype = DTYPES[req.options.dtype]
        self.itemsize = self.dtype.itemsize

        if (
            req.options.fault is not None
            and req.options.fault.node not in prepared.by_id
        ):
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

        aligned, self.channel_index = align_channels(req)

        # 逻辑张量 -> 规范窗口结果与其规范持有设备
        self.canon: dict[str, WindowTensor] = {}
        self.canon_device: dict[str, str] = {}
        for name, wt in aligned.items():
            self.canon[name] = wt
            self.canon_device[name] = "cpu"

        # 逻辑张量 -> {目标设备: 窗口镜像}
        self.mirrors: dict[str, dict[str, WindowTensor]] = {}

        self.copies: list[CopyRecord] = []
        self.cpu_ops: list[OpRecord] = []
        self.accel_ops: list[OpRecord] = []
        self.failed_attempts: list[OpRecord] = []
        self.bad_slots: list[BadSlot] = []

        self.fallback_nodes: set[str] = set()
        self.fault_event: FaultEvent | None = None
        self.notes: list[str] = []
        self.completed: set[str] = set()

        if req.options.fault is not None:
            fnode = req.options.fault.node
            if self.plan.assignment.get(fnode) != "accel":
                self.notes.append(
                    f"故障注入目标 {fnode} 的计划设备为 "
                    f"{self.plan.assignment.get(fnode)}（{self.plan.reasons.get(fnode)}）；"
                    "该节点不会在加速端执行，因此本次没有触发部分写入故障。"
                )

    # ---------------- 跨端复制（含掩码/索引记账） ----------------

    def ensure(
        self,
        tensor_id: str,
        target_device: str,
        reason: str,
        due_to_fault: bool = False,
    ) -> WindowTensor:
        mirrors = self.mirrors.setdefault(tensor_id, {})
        if target_device in mirrors:
            return mirrors[target_device]

        holder_device = self.canon_device[tensor_id]
        canon_wt = self.canon[tensor_id]
        if holder_device == target_device:
            return canon_wt

        seq_no = len(self.copies) + 1

        # 情形 A：原始稀疏通道首次 H2D —— 传读数列 + 序号索引列，
        # 加速端按相对槽位索引散射成定长窗口缓冲与掩码。
        if (
            tensor_id in self.req.channels
            and holder_device == "cpu"
            and target_device == "accel"
        ):
            ch = self.req.channels[tensor_id]
            values_tx = np.asarray(ch.values, dtype=self.dtype).copy()
            index_tx = self.channel_index[tensor_id].copy()  # int64 相对槽位
            data_bytes = int(values_tx.nbytes)
            index_bytes = int(index_tx.nbytes)
            mask_bytes = 0

            dev_data = np.zeros(self.length, dtype=self.dtype)
            dev_valid = np.zeros(self.length, dtype=bool)
            dev_data[index_tx] = values_tx
            dev_valid[index_tx] = True
            mirror_wt = WindowTensor(data=dev_data, valid=dev_valid)

            record = CopyRecord(
                seq=seq_no,
                tensor=tensor_id,
                direction="host_to_accel",
                bytes=data_bytes + index_bytes,
                elements=int(values_tx.shape[0]),
                reason=(
                    reason
                    + "；稀疏通道入口按实际上报复制读数与采样序号索引"
                    f"（{len(ch.seq)} 条，索引 int64），加速端散射对齐"
                ),
                due_to_fault=due_to_fault,
                data_bytes=data_bytes,
                mask_bytes=mask_bytes,
                index_bytes=index_bytes,
            )
            self.copies.append(record)
            mirrors[target_device] = mirror_wt
            return mirror_wt

        # 情形 B：已对齐窗口张量跨端 —— 复制定长值缓冲 + 有效性掩码。
        data_tx = canon_wt.data.copy()
        mask_tx = canon_wt.valid.copy()
        data_bytes = int(data_tx.nbytes)
        mask_bytes = int(mask_tx.nbytes)
        index_bytes = 0
        direction = (
            "host_to_accel"
            if holder_device == "cpu" and target_device == "accel"
            else "accel_to_host"
        )
        mirror_wt = WindowTensor(data=data_tx, valid=mask_tx)

        record = CopyRecord(
            seq=seq_no,
            tensor=tensor_id,
            direction=direction,
            bytes=data_bytes + mask_bytes,
            elements=int(data_tx.shape[0]),
            reason=(
                reason
                + f"；对齐窗口载荷：值缓冲 {data_bytes}B + 有效性掩码 {mask_bytes}B"
            ),
            due_to_fault=due_to_fault,
            data_bytes=data_bytes,
            mask_bytes=mask_bytes,
            index_bytes=index_bytes,
        )
        self.copies.append(record)
        mirrors[target_device] = mirror_wt
        return mirror_wt

    # ---------------- 算子记录与节点执行 ----------------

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

    def run_cpu_node(self, node, recovered: bool = False) -> WindowTensor:
        due = node.id in self.fallback_nodes
        input_wts = [
            self.ensure(
                ref,
                "cpu",
                reason=f"CPU 执行 {node.id}({node.op.value})，准备窗口输入 {ref}",
                due_to_fault=due,
            )
            for ref in node.inputs
        ]
        raw_out = self.cpu_backend.run(
            node, [wt.data for wt in input_wts]
        )
        out_wt, bad = finalize_masked_output(
            node, input_wts, raw_out, self.start
        )
        self.bad_slots.extend(bad)

        self.canon[node.id] = out_wt
        self.canon_device[node.id] = "cpu"
        self.cpu_ops.append(
            self._op_record(
                node.id,
                node.op.value,
                "cpu",
                "recovered_cpu" if recovered else "ok",
                recovered,
                detail="加速端部分写入故障后，由 CPU 按窗口掩码补算"
                if recovered
                else None,
            )
        )
        self.completed.add(node.id)
        return out_wt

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
                    f"仅写入 {exc.written_elements}/{exc.total_elements} 个窗口元素后报错："
                    f"{exc}"
                ),
            )
        )

        # 沿用原回退规则：故障节点 + 全部下游进入 CPU 回退分支
        self.fallback_nodes.add(node.id)
        self.fallback_nodes.update(self.prepared.descendants[node.id])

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

        # 故障节点立即 CPU 补算（输入按需从各自端取回，复制标 due_to_fault）
        self.run_cpu_node(node, recovered=True)

    def run_accel_node(self, node) -> None:
        input_wts = [
            self.ensure(
                ref,
                "accel",
                reason=f"加速端执行 {node.id}({node.op.value})，准备窗口输入 {ref}",
            )
            for ref in node.inputs
        ]
        try:
            raw_out = self.accel_backend.run(
                node, [wt.data for wt in input_wts], tensor_id=node.id
            )
        except AcceleratorPartialWriteError as exc:
            self._handle_partial_fault(node, exc)
            return

        out_wt, bad = finalize_masked_output(
            node, input_wts, raw_out, self.start
        )
        self.bad_slots.extend(bad)
        self.canon[node.id] = out_wt
        self.canon_device[node.id] = "accel"
        self.accel_ops.append(
            self._op_record(node.id, node.op.value, "accel", "ok", False)
        )
        self.completed.add(node.id)

    # ---------------- 主流程 ----------------

    def run(self) -> dict[str, WindowTensor]:
        for nid in self.prepared.topo_order:
            if nid in self.completed:
                continue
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

        return {out: self.canon[out] for out in self.prepared.outputs}


# ----------------------------- 全程 CPU 参考与比对 -----------------------------


def run_window_cpu_reference(
    req: WindowInferRequest, prepared: PreparedGraph
) -> tuple[dict[str, WindowTensor], list[BadSlot]]:
    """独立全程 CPU 缺采语义参考：重新对齐、全新数组、按拓扑序掩码计算。"""
    aligned, _ = align_channels(req)
    values: dict[str, WindowTensor] = dict(aligned)
    bad_slots: list[BadSlot] = []

    for nid in prepared.topo_order:
        node = prepared.by_id[nid]
        input_wts = [values[ref] for ref in node.inputs]
        raw_out = compute_op(
            node.op.value,
            [wt.data for wt in input_wts],
            lo=node.min,
            hi=node.max,
        )
        out_wt, bad = finalize_masked_output(
            node, input_wts, raw_out, req.window.start
        )
        values[nid] = out_wt
        bad_slots.extend(bad)

    return {out: values[out] for out in prepared.outputs}, bad_slots


def compare_window_results(
    actual: dict[str, WindowTensor], reference: dict[str, WindowTensor]
) -> tuple[bool, bool, bool, float]:
    """返回 (逐位一致含空位, 空位掩码一致, allclose, 有效槽最大绝对差)。"""
    exact = True
    null_pattern_match = True
    allclose = True
    max_abs_diff = 0.0

    for key, ref_wt in reference.items():
        act_wt = actual[key]
        if not np.array_equal(act_wt.valid, ref_wt.valid):
            null_pattern_match = False
            exact = False
        if act_wt.data.dtype != ref_wt.data.dtype or not np.array_equal(
            act_wt.data, ref_wt.data
        ):
            exact = False
        mask = ref_wt.valid
        if mask.any():
            act_v = act_wt.data[mask].astype(np.float64)
            ref_v = ref_wt.data[mask].astype(np.float64)
            with np.errstate(over="ignore", invalid="ignore"):
                diff = np.abs(act_v - ref_v)
                if diff.size:
                    max_abs_diff = max(max_abs_diff, float(np.nanmax(diff)))
            if not np.allclose(act_v, ref_v, rtol=1e-6, atol=1e-7):
                allclose = False

    return exact, null_pattern_match, allclose, max_abs_diff


def build_non_finite_occurrences(
    bad_slots: list[BadSlot], prepared: PreparedGraph
) -> list[NonFiniteOccurrence]:
    """把节点级非有限槽位映射到受影响的图输出，去重并按输出/序号排序。"""
    output_order = {o: i for i, o in enumerate(prepared.outputs)}
    seen: set[tuple[str, int]] = set()
    occurrences: list[NonFiniteOccurrence] = []

    for bad in bad_slots:
        affected = [
            o
            for o in prepared.outputs
            if o == bad.node or o in prepared.descendants[bad.node]
        ]
        for out_name in affected:
            key = (out_name, bad.seq)
            if key in seen:
                continue
            seen.add(key)
            occurrences.append(
                NonFiniteOccurrence(
                    output=out_name,
                    node=bad.node,
                    op=bad.op,
                    seq=bad.seq,
                    window_index=bad.window_index,
                    value=bad.kind,
                )
            )

    occurrences.sort(key=lambda o: (output_order[o.output], o.seq, o.node))
    return occurrences


def serialize_nullable(wt: WindowTensor) -> list[float | None]:
    values: list[float | None] = wt.data.tolist()
    for i, valid in enumerate(wt.valid):
        if not valid:
            values[i] = None
    return values


# ----------------------------- 响应组装 -----------------------------


def _build_report(
    engine: WindowHybridEngine, prepared: PreparedGraph
) -> ExecutionReport:
    h2d = sum(c.bytes for c in engine.copies if c.direction == "host_to_accel")
    d2h = sum(c.bytes for c in engine.copies if c.direction == "accel_to_host")
    summary = CopyBytesSummary(
        host_to_accel=h2d,
        accel_to_host=d2h,
        total=h2d + d2h,
        data_bytes=sum(c.data_bytes for c in engine.copies),
        mask_bytes=sum(c.mask_bytes for c in engine.copies),
        index_bytes=sum(c.index_bytes for c in engine.copies),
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

    preserved = (
        list(engine.fault_event.preserved_nodes)
        if engine.fault_event is not None
        else [rec.node for rec in engine.cpu_ops + engine.accel_ops]
    )

    return ExecutionReport(
        order=prepared.topo_order,
        placement=placement,
        cpu_ops=engine.cpu_ops,
        accel_ops=engine.accel_ops,
        failed_accel_attempts=engine.failed_attempts,
        copies=engine.copies,
        copy_bytes=summary,
        fault=engine.fault_event,
        preserved_nodes=preserved,
        notes=engine.notes,
    )


def run_window_inference(
    req: WindowInferRequest, prepared: PreparedGraph
) -> WindowInferResponse:
    engine = WindowHybridEngine(req, prepared)
    actual = engine.run()

    # 输入齐全却非有限：优先报输出名 + 采样序号（这类位置绝不落成 null），
    # 无需再跑参考比对。
    occurrences = build_non_finite_occurrences(engine.bad_slots, prepared)
    if occurrences:
        raise NonFiniteResultError(occurrences)

    cpu_reference: WindowCpuReference | None = None
    if req.options.include_cpu_reference:
        ref_arrays, _ref_bad = run_window_cpu_reference(req, prepared)
        exact, null_match, allclose, max_diff = compare_window_results(
            actual, ref_arrays
        )
        cpu_reference = WindowCpuReference(
            results={k: serialize_nullable(v) for k, v in ref_arrays.items()},
            exact_match=exact,
            null_pattern_match=null_match,
            allclose=allclose,
            max_abs_diff=max_diff,
            dtype=req.options.dtype,
        )

    alignment = [
        WindowAlignment(
            output=out_name,
            valid_count=int(actual[out_name].valid.sum()),
            null_count=int((~actual[out_name].valid).sum()),
            null_indexes=np.where(~actual[out_name].valid)[0].tolist(),
            null_seq=[
                req.window.start + i
                for i in np.where(~actual[out_name].valid)[0].tolist()
            ],
        )
        for out_name in prepared.outputs
    ]

    report = _build_report(engine, prepared)
    cb = report.copy_bytes
    null_summary = "; ".join(
        f"{a.output} 空位 {a.null_count}/{req.window.length}"
        f"（序号 {a.null_seq}）"
        if a.null_seq
        else f"{a.output} 无空位"
        for a in alignment
    )

    if engine.fault_event is not None:
        message = (
            f"缺采窗口推理完成并触发中途回退：窗口起始 {req.window.start}、"
            f"长度 {req.window.length}；{null_summary}；"
            f"加速端节点 {engine.fault_event.node} 仅写入 "
            f"{engine.fault_event.written_elements}/{engine.fault_event.total_elements} "
            "个窗口元素后报错，已按原回退规则将 "
            f"{', '.join(engine.fault_event.recomputed_nodes)} 改由 CPU 完成，"
            f"保留 {len(engine.fault_event.preserved_nodes)} 个已完成节点；"
            f"跨端复制 {cb.total}B（H2D {cb.host_to_accel}/D2H {cb.accel_to_host}；"
            f"值 {cb.data_bytes}B + 掩码 {cb.mask_bytes}B + 索引 {cb.index_bytes}B）；"
            f"空位与数值和全程 CPU 一致="
            f"{cpu_reference.exact_match if cpu_reference else 'n/a'}。"
        )
    else:
        message = (
            f"缺采窗口推理完成：窗口起始 {req.window.start}、长度 {req.window.length}；"
            f"{null_summary}；CPU 实际执行 {len(engine.cpu_ops)} 个算子、"
            f"模拟加速端 {len(engine.accel_ops)} 个算子；"
            f"跨端复制合计 {cb.total}B（H2D {cb.host_to_accel}/D2H {cb.accel_to_host}；"
            f"值缓冲 {cb.data_bytes}B + 掩码 {cb.mask_bytes}B + 索引 {cb.index_bytes}B）；"
            f"空位与数值和全程 CPU 逐位一致="
            f"{cpu_reference.exact_match if cpu_reference else 'n/a'}。"
        )

    return WindowInferResponse(
        request_id=uuid.uuid4().hex[:12],
        message=message,
        dtype=req.options.dtype,
        window=WindowEcho(start=req.window.start, length=req.window.length),
        results={k: serialize_nullable(v) for k, v in actual.items()},
        alignment=alignment,
        execution=report,
        cpu_reference=cpu_reference,
    )
