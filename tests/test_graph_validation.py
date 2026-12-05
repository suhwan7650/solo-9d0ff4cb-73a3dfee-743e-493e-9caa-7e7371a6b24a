"""图校验相关测试。"""

import copy

import pytest

from app.graph import GraphError, prepare_graph
from app.samples import SAMPLES
from app.schemas import InferRequest


def load(name: str = "mixed") -> InferRequest:
    return InferRequest.model_validate(SAMPLES[name])


def test_builtin_samples_prepare():
    for name in ("mixed", "fault", "cpu"):
        prep = prepare_graph(load(name))
        assert prep.topo_order == [
            "cpu_clamp",
            "cpu_relu",
            "acc_relu",
            "acc_mul",
            "acc_add",
        ]
        assert prep.output_len["acc_mul"] == 8


def test_unknown_node_reference_rejected():
    req = load()
    # acc_mul 是二元节点（nodes[3]），保留 2 个输入但把第二个改成不存在的引用
    req.graph.nodes[3].inputs = ["acc_relu", "ghost"]
    with pytest.raises(GraphError, match="不存在"):
        prepare_graph(req)


def test_unknown_output_rejected():
    req = load()
    req.graph.outputs = ["nope"]
    with pytest.raises(GraphError, match="outputs 引用"):
        prepare_graph(req)


def test_cycle_rejected():
    req = load()
    # 制造 cpu_relu -> cpu_clamp 的回边（cpu_clamp 当前依赖 x）
    req.graph.nodes[0].inputs = ["cpu_relu"]
    with pytest.raises(GraphError, match="环"):
        prepare_graph(req)


def test_clamp_requires_bounds_and_order():
    req = load()
    req.graph.nodes[0].max = None
    with pytest.raises(GraphError, match="min 和 max"):
        prepare_graph(req)

    req2 = load()
    req2.graph.nodes[0].min, req2.graph.nodes[0].max = 2.0, 1.0
    with pytest.raises(GraphError, match="不能大于"):
        prepare_graph(req2)


def test_arity_mismatch():
    req = load()
    req.graph.nodes[1].inputs = ["cpu_clamp", "x"]  # relu 只接受 1 个
    with pytest.raises(GraphError, match="需要 1 个输入"):
        prepare_graph(req)


def test_input_name_collision_with_node_id():
    req = load()
    req.inputs["cpu_clamp"] = [1.0, 2.0]
    with pytest.raises(GraphError, match="与输入张量同名"):
        prepare_graph(req)


def test_binary_length_mismatch():
    req = load()
    req.inputs["scale"] = [1.0, 2.0, 3.0]  # 长度 3，x 长度 8
    with pytest.raises(GraphError, match="长度不一致"):
        prepare_graph(req)


def test_clamp_explicit_accel_rejected():
    req = load()
    req.graph.nodes[0].device = "accel"
    with pytest.raises(GraphError, match="clamp"):
        prepare_graph(req)


def test_empty_input_rejected():
    req = load()
    req.inputs["x"] = []
    with pytest.raises(GraphError, match="非空一维"):
        prepare_graph(req)


def test_fault_target_must_exist_at_engine_level():
    from app.engine import run_inference

    req = load("fault")
    req.options.fault.node = "missing_node"
    prep = prepare_graph(req)
    with pytest.raises(GraphError, match="fault.node"):
        run_inference(req, prep)


def test_sample_dicts_are_plain_json_safe():
    # 样例必须能直接作为 HTTP JSON 体（无 numpy 等对象）
    import json

    json.dumps(SAMPLES)
    assert copy.deepcopy(SAMPLES)["fault"]["options"]["fault"]["node"] == "acc_mul"
