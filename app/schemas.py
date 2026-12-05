"""请求/响应 Pydantic 模型。

图的引用约定：
- ``inputs`` 的 key 是请求自带的一维张量名，初始位于 CPU 主机内存；
- 每个节点的 ``inputs`` 是引用列表，元素要么是 ``inputs`` 中的张量名，
  要么是前置节点的 ``id``；
- 节点 id 与输入张量名不允许重名。
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class OpName(str, Enum):
    add = "add"
    mul = "mul"
    relu = "relu"
    clamp = "clamp"


class NodeSpec(BaseModel):
    id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z_][A-Za-z0-9_.-]*$",
        description="节点唯一标识，可被后续节点引用",
    )
    op: OpName = Field(description="算子类型：add / mul / relu / clamp")
    inputs: list[str] = Field(
        default_factory=list,
        description="输入引用：一维输入张量名或前置节点 id；add/mul 需 2 个，relu/clamp 需 1 个",
    )
    min: float | None = Field(default=None, description="clamp 下界（含）")
    max: float | None = Field(default=None, description="clamp 上界（含）")
    device: Literal["auto", "cpu", "accel"] = Field(
        default="auto",
        description="放置提示：auto 由成本策略决定；cpu/accel 为显式指定（clamp 只能 cpu）",
    )


class GraphSpec(BaseModel):
    nodes: list[NodeSpec] = Field(min_length=1, description="计算图节点（允许分支与汇合）")
    outputs: list[str] = Field(min_length=1, description="需要返回结果的节点 id 列表")


class FaultSpec(BaseModel):
    """模拟加速端故障注入。

    被指定节点在加速端执行时，内核只写入 ``partial_elements`` 个元素
    （缺省为长度的一半）后抛出部分写入错误，引擎随即把该节点及其下游
    分支改用 CPU 完成。
    """

    node: str = Field(description="在加速端触发部分写入故障的节点 id")
    partial_elements: int | None = Field(
        default=None, ge=0, description="故障前实际写入的元素数；缺省为 ceil(n/2)"
    )
    error: str = Field(
        default="SimulatedAcceleratorError: kernel aborted after partial output write",
        description="上报的故障描述",
    )


class RunOptions(BaseModel):
    dtype: Literal["float32", "float64"] = Field(
        default="float32", description="张量 dtype；跨端复制字节数按 itemsize 计算"
    )
    placement: Literal["auto", "cpu"] = Field(
        default="auto",
        description="auto=成本感知混合放置（clamp 固定 CPU）；cpu=全程 CPU（等价参考运行）",
    )
    fault: FaultSpec | None = Field(default=None, description="可选的加速端中途故障注入")
    include_cpu_reference: bool = Field(
        default=True, description="是否额外跑一遍全程 CPU 参考并逐元素比对"
    )


class InferRequest(BaseModel):
    inputs: dict[str, list[float]] = Field(
        description="命名的一维张量，例如 {\"x\": [-2.0, -1.0, 0.0]}",
    )
    graph: GraphSpec
    options: RunOptions = Field(default_factory=RunOptions)


# ----------------------------- 响应模型 -----------------------------


class OpRecord(BaseModel):
    node: str
    op: str
    device: Literal["cpu", "accel"]
    elements: int = Field(description="输出一维张量长度")
    output_bytes: int = Field(description="输出张量字节数 = elements * itemsize")
    status: Literal["ok", "failed_partial", "recovered_cpu"] = "ok"
    recovered_from_fault: bool = False
    detail: str | None = None


class CopyRecord(BaseModel):
    seq: int
    tensor: str = Field(description="被复制的逻辑张量名（输入名或节点 id）")
    direction: Literal["host_to_accel", "accel_to_host"]
    bytes: int
    elements: int
    reason: str
    due_to_fault: bool = False


class FaultEvent(BaseModel):
    node: str
    op: str
    attempted_device: str = "accel"
    written_elements: int
    total_elements: int
    partial_write_bytes: int
    error: str
    fallback_device: str = "cpu"
    recomputed_nodes: list[str] = Field(description="故障后在 CPU 上重算/补算的节点")
    preserved_nodes: list[str] = Field(
        description="故障前已算好、结果被保留且未重算的节点（含无关分支）"
    )
    fallback_copy_seqs: list[int] = Field(
        default_factory=list, description="回退过程中产生的跨端复制序号"
    )


class PlacementDecision(BaseModel):
    node: str
    op: str
    planned_device: Literal["cpu", "accel"]
    reason: str
    pinned: bool = False


class CopyBytesSummary(BaseModel):
    host_to_accel: int = 0
    accel_to_host: int = 0
    total: int = 0


class ExecutionReport(BaseModel):
    order: list[str]
    placement: list[PlacementDecision]
    cpu_ops: list[OpRecord]
    accel_ops: list[OpRecord]
    failed_accel_attempts: list[OpRecord]
    copies: list[CopyRecord]
    copy_bytes: CopyBytesSummary
    fault: FaultEvent | None = None
    preserved_nodes: list[str] = Field(
        default_factory=list,
        description="本次运行中被保留复用的已完成节点结果（未重复计算）",
    )
    notes: list[str] = Field(default_factory=list)


class CpuReference(BaseModel):
    results: dict[str, list[float]]
    exact_match: bool = Field(description="与混合执行结果是否逐位一致")
    allclose: bool
    max_abs_diff: float
    dtype: str


class InferResponse(BaseModel):
    request_id: str
    message: str
    dtype: str
    results: dict[str, list[float]]
    execution: ExecutionReport
    cpu_reference: CpuReference | None = None
