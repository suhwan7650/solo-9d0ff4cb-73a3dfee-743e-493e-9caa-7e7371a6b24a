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

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator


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
    bytes: int = Field(
        description="本次跨端实际复制的总字节 = data_bytes + mask_bytes + index_bytes"
    )
    elements: int = Field(description="本次复制的值元素数（稀疏入口为收到的条数，对齐张量为窗口长度）")
    reason: str
    due_to_fault: bool = False
    data_bytes: int = Field(
        default=0, description="读数/值缓冲字节数（元素数 × dtype itemsize）"
    )
    mask_bytes: int = Field(
        default=0, description="随对齐窗口传递的有效性掩码字节数（bool，1 字节/槽）"
    )
    index_bytes: int = Field(
        default=0, description="随稀疏通道入口传递的采样序号索引字节数（int64，8 字节/条）"
    )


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
    data_bytes: int = Field(
        default=0, description="所有复制中值缓冲字节合计（跨方向）"
    )
    mask_bytes: int = Field(
        default=0, description="所有复制中有效性掩码字节合计（跨方向）"
    )
    index_bytes: int = Field(
        default=0, description="所有复制中采样序号索引字节合计（跨方向）"
    )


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


# --------------------- 缺采窗口 API（/api/v1/window-infer） ---------------------


class WindowSpec(BaseModel):
    """采样窗口：槽位 ``i``（0-based）对应全局采样序号 ``start + i``。"""

    model_config = ConfigDict(populate_by_name=True)

    start: int = Field(
        ge=0,
        validation_alias=AliasChoices(
            "start", "start_seq", "window_start", "begin_seq", "startIndex"
        ),
        description="采样窗口起始全局序号（含）",
    )
    length: int = Field(
        ge=1,
        le=100_000,
        validation_alias=AliasChoices(
            "length", "window_length", "size", "count", "windowSize"
        ),
        description="窗口长度（槽位数）",
    )


class ChannelSamples(BaseModel):
    """单个通道在本窗口内实际收到的采样：序号列与读数列一一对应。

    序号不必连续、可错位；未列出的窗口槽位即“漏采”，对齐后输出 null。
    ``seq`` / ``values`` 也接受常见别名 ``indices`` / ``readings``。
    """

    model_config = ConfigDict(populate_by_name=True)

    seq: list[int] = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            "seq", "seqs", "sequence", "sequences", "indices", "index", "seqList"
        ),
        description="已收到采样的全局序号列表（须落在窗口内且不重复）",
    )
    values: list[float] = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            "values", "value", "readings", "reading", "data", "samples"
        ),
        description="与 seq 一一对应的有限读数",
    )

    @model_validator(mode="after")
    def _seq_values_same_length(self) -> "ChannelSamples":
        if len(self.seq) != len(self.values):
            raise ValueError(
                f"通道采样 seq 长度 {len(self.seq)} 与 values 长度 {len(self.values)} 不一致"
            )
        return self


class WindowInferRequest(BaseModel):
    """缺采窗口推理请求。

    窗口既可嵌套在 ``window: {start, length}`` 中给出，也可在请求顶层直接给
    ``start`` / ``length``；``channels`` 的键即图中输入张量（通道）名，
    ``graph`` 与原 ``/api/v1/infer`` 完全同格式。
    """

    model_config = ConfigDict(populate_by_name=True)

    window: WindowSpec | None = Field(
        default=None, description="采样窗口描述；与顶层 start/length 二选一或互补"
    )
    start: int | None = Field(default=None, ge=0, description="顶层窗口起始序号（便捷写法）")
    length: int | None = Field(
        default=None, ge=1, le=100_000, description="顶层窗口长度（便捷写法）"
    )
    channels: dict[str, ChannelSamples] = Field(
        min_length=1,
        description="通道名 -> 收到的采样序号与读数；键名必须与 graph 中的输入引用一致",
    )
    graph: GraphSpec = Field(description="原格式计算图（nodes/outputs，算子与校验规则不变）")
    options: RunOptions = Field(default_factory=RunOptions)

    @model_validator(mode="after")
    def _resolve_window(self) -> "WindowInferRequest":
        if self.window is None:
            if self.start is None or self.length is None:
                raise ValueError(
                    "必须提供 window={start,length}，或在顶层同时给出 start 与 length"
                )
            self.window = WindowSpec(start=self.start, length=self.length)
        else:
            if self.start is None:
                self.start = self.window.start
            if self.length is None:
                self.length = self.window.length
        return self


class WindowEcho(BaseModel):
    start: int
    length: int


class WindowAlignment(BaseModel):
    """单个输出按窗口序号排齐后的缺采空位明细。"""

    output: str = Field(description="输出节点名")
    valid_count: int
    null_count: int
    null_indexes: list[int] = Field(description="填 null 的窗口槽位（0-based）")
    null_seq: list[int] = Field(description="填 null 的全局采样序号（start + 槽位）")


class NonFiniteOccurrence(BaseModel):
    """“输入齐全却算出非有限结果”的一次上报：输出名 + 采样序号。"""

    output: str = Field(description="受影响的图输出名")
    node: str = Field(description="实际产生非有限值的节点 id")
    op: str
    seq: int = Field(description="全局采样序号")
    window_index: int = Field(description="窗口槽位")
    value: str = Field(description="非有限值类别：nan / inf / -inf")


class WindowCpuReference(BaseModel):
    results: dict[str, list[float | None]] = Field(
        description="独立全程 CPU 缺采语义参考：缺采位置为 null"
    )
    exact_match: bool = Field(description="空位掩码与有效数值是否与混合执行逐位一致")
    null_pattern_match: bool = Field(description="null 位置（缺采传播）是否完全一致")
    allclose: bool
    max_abs_diff: float = Field(description="仅在双方均有效槽位上统计")
    dtype: str


class WindowInferResponse(BaseModel):
    request_id: str
    message: str
    dtype: str
    window: WindowEcho
    results: dict[str, list[float | None]] = Field(
        description="各输出按窗口序号排齐的结果；仅受缺采传播影响的位置为 null"
    )
    alignment: list[WindowAlignment]
    execution: ExecutionReport
    cpu_reference: WindowCpuReference | None = None
