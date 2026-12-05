"""内置样例图。

``mixed``：带两条分支的小图，两端都实际计算。
- CPU 分支：``cpu_clamp``（clamp，加速端不支持，固定 CPU）
  -> ``cpu_relu``（clamp 的直接邻域，按亲和策略留在 CPU）；
- 加速分支：``acc_relu -> acc_mul -> acc_add`` 全部由模拟加速端执行，
  共享输入 x / scale 与独立输入 bias；
两条分支的结果都作为输出返回。

``fault``：同一张图，注入 ``acc_mul`` 节点在加速端只写入 4/8 个元素
后报错，验证 CPU 回退、无关 CPU 分支结果保留以及与全程 CPU 一致。
"""

from __future__ import annotations

SAMPLE_INPUTS = {
    "x": [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, -0.5],
    "scale": [1.0, 2.0, 0.5, 3.0, 2.0, 1.0, 0.25, 4.0],
    "bias": [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8],
}

SAMPLE_NODES = [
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

SAMPLE_OUTPUTS = ["cpu_relu", "acc_add"]

MIXED_SAMPLE = {
    "inputs": SAMPLE_INPUTS,
    "graph": {"nodes": SAMPLE_NODES, "outputs": SAMPLE_OUTPUTS},
    "options": {"dtype": "float32", "placement": "auto", "fault": None},
}

FAULT_SAMPLE = {
    "inputs": SAMPLE_INPUTS,
    "graph": {"nodes": SAMPLE_NODES, "outputs": SAMPLE_OUTPUTS},
    "options": {
        "dtype": "float32",
        "placement": "auto",
        "fault": {
            "node": "acc_mul",
            "partial_elements": 4,
            "error": "SimulatedAcceleratorError: acc_mul kernel aborted after 4/8 partial writes",
        },
    },
}

CPU_SAMPLE = {
    "inputs": SAMPLE_INPUTS,
    "graph": {"nodes": SAMPLE_NODES, "outputs": SAMPLE_OUTPUTS},
    "options": {"dtype": "float32", "placement": "cpu", "fault": None},
}

SAMPLES: dict[str, dict] = {
    "mixed": MIXED_SAMPLE,
    "fault": FAULT_SAMPLE,
    "cpu": CPU_SAMPLE,
}

SAMPLE_DESCRIPTIONS = {
    "mixed": "正常混合执行：CPU 跑 clamp+邻接 ReLU，模拟加速端跑 ReLU→Mul→Add 分支",
    "fault": "中途回退：acc_mul 在加速端只写 4/8 个元素即报错，该分支改 CPU，CPU 分支结果保留",
    "cpu": "全程 CPU 对照运行（不使用加速端）",
}
