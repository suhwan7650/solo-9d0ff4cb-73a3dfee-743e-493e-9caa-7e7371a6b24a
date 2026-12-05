"""缺采窗口 API 的内置样例（纯 JSON 可序列化 dict）。

``gap``：沿用 mixed 样例的计算图与读数，但窗口起始序号 1000、长度 8；
两条通道**错位缺采**——
- ``x`` 缺槽位 2（序号 1002）与 6（序号 1006）；
- ``scale`` 缺槽位 1（序号 1001）与 5（序号 1005）；
- ``bias`` 全收到。

缺采传播后的空位：
- 输出 ``cpu_relu``（只依赖 x）：槽位 {2,6} -> 序号 [1002,1006] 为 null；
- 输出 ``acc_add``（依赖 x 链与 scale、bias）：槽位 {1,2,5,6}
  -> 序号 [1001,1002,1005,1006] 为 null。

``gap_fault``：同一缺口样例，在加速端 ``acc_mul`` 注入 4/8 部分写入，
验证窗口掩码语义下沿用原回退规则、空位与数值和全 CPU 一致。

``nonfinite``：两条通道在序号 0 处输入齐全，但 float32 下
``1e30 * 1e30`` 溢出为 inf；API 应返回 400 ``non_finite_result``，
报出输出名 ``big`` 与采样序号 0（该位置不得填 null）。
"""

from __future__ import annotations

WINDOW_START = 1000
WINDOW_LENGTH = 8

# 与 app/samples.py 的 SAMPLE_INPUTS 同序读数（槽位 0..7 对应序号 1000+i）
_X_FULL = [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, -0.5]
_SCALE_FULL = [1.0, 2.0, 0.5, 3.0, 2.0, 1.0, 0.25, 4.0]
_BIAS_FULL = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]

# x 收到槽位 {0,1,3,4,5,7}（缺 2、6）
_X_SLOTS = [0, 1, 3, 4, 5, 7]
# scale 收到槽位 {0,2,3,4,6,7}（缺 1、5）
_SCALE_SLOTS = [0, 2, 3, 4, 6, 7]
_BIAS_SLOTS = list(range(8))


def _channel(slots: list[int], values_full: list[float]) -> dict:
    return {
        "seq": [WINDOW_START + i for i in slots],
        "values": [values_full[i] for i in slots],
    }


GAP_CHANNELS = {
    "x": _channel(_X_SLOTS, _X_FULL),
    "scale": _channel(_SCALE_SLOTS, _SCALE_FULL),
    "bias": _channel(_BIAS_SLOTS, _BIAS_FULL),
}

WINDOW_NODES = [
    {
        "id": "cpu_clamp",
        "op": "clamp",
        "inputs": ["x"],
        "min": -1.0,
        "max": 1.0,
        "device": "auto",
    },
    {
        "id": "cpu_relu",
        "op": "relu",
        "inputs": ["cpu_clamp"],
        "device": "auto",
    },
    {
        "id": "acc_relu",
        "op": "relu",
        "inputs": ["x"],
        "device": "auto",
    },
    {
        "id": "acc_mul",
        "op": "mul",
        "inputs": ["acc_relu", "scale"],
        "device": "auto",
    },
    {
        "id": "acc_add",
        "op": "add",
        "inputs": ["acc_mul", "bias"],
        "device": "auto",
    },
]

WINDOW_OUTPUTS = ["cpu_relu", "acc_add"]

GAP_SAMPLE = {
    "window": {"start": WINDOW_START, "length": WINDOW_LENGTH},
    "channels": GAP_CHANNELS,
    "graph": {"nodes": WINDOW_NODES, "outputs": WINDOW_OUTPUTS},
    "options": {"dtype": "float32", "placement": "auto", "fault": None},
}

GAP_FAULT_SAMPLE = {
    "window": {"start": WINDOW_START, "length": WINDOW_LENGTH},
    "channels": GAP_CHANNELS,
    "graph": {"nodes": WINDOW_NODES, "outputs": WINDOW_OUTPUTS},
    "options": {
        "dtype": "float32",
        "placement": "auto",
        "fault": {
            "node": "acc_mul",
            "partial_elements": 4,
            "error": "SimulatedAcceleratorError: acc_mul kernel aborted after 4/8 partial window writes",
        },
    },
}

NONFINITE_SAMPLE = {
    "window": {"start": 0, "length": 2},
    "channels": {
        "a": {"seq": [0, 1], "values": [1e30, 1e30]},
        "b": {"seq": [0, 1], "values": [1e30, 1.0]},
    },
    "graph": {
        "nodes": [
            {"id": "big_mul", "op": "mul", "inputs": ["a", "b"], "device": "auto"}
        ],
        "outputs": ["big_mul"],
    },
    "options": {"dtype": "float32", "placement": "auto", "fault": None},
}

WINDOW_SAMPLES: dict[str, dict] = {
    "gap": GAP_SAMPLE,
    "gap_fault": GAP_FAULT_SAMPLE,
    "nonfinite": NONFINITE_SAMPLE,
}

WINDOW_SAMPLE_DESCRIPTIONS = {
    "gap": (
        "含缺口样例：窗口 1000..1007 共 8 槽，x 与 scale 两路错位缺采；"
        "cpu_relu 在序号 1002/1006 为 null，acc_add 在 1001/1002/1005/1006 为 null；"
        "响应含掩码/索引字节记账"
    ),
    "gap_fault": (
        "缺口 + 加速端 acc_mul 只写 4/8 后部分写入回退：空位与数值同无故障缺口样例、"
        "同全程 CPU 参考完全一致，回退 D2H 复制计入掩码字节"
    ),
    "nonfinite": (
        "输入齐全但 float32 乘法溢出为 inf：API 返回 400 non_finite_result，"
        "报出输出名 big_mul 与采样序号 0"
    ),
}
