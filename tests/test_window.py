"""缺采窗口 API 的行为测试。

覆盖：
- 两路错位缺采的 null 排齐与数值（含手工推导的小图）；
- 与独立全程 CPU 缺采参考的空位/数值逐位一致；
- 掩码/索引字节记账口径（稀疏索引 int64、掩码 bool、实际复制量）；
- 加速端部分写入后的原规则回退，空位与数值同全 CPU；
- 输入齐全却非有限 -> 400 non_finite_result（输出名 + 采样序号）；
- 窗口/通道别名与扁平字段、路径别名、demo/样例端点、校验映射。
"""

import copy

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import WindowInferRequest
from app.window_engine import (
    NonFiniteResultError,
    WindowRequestError,
    prepare_window_graph,
    run_window_inference,
)
from app.window_samples import WINDOW_SAMPLES

client = TestClient(app)

WINDOW_PATH = "/api/v1/window-infer"


def post_window(payload):
    return client.post(WINDOW_PATH, json=payload)


def run_direct(payload):
    req = WindowInferRequest.model_validate(payload)
    prep = prepare_window_graph(req)
    return run_window_inference(req, prep), req, prep


# ---------------------------------------------------------------- 样例

def test_window_samples_are_json_safe_and_complete():
    import json

    json.dumps(WINDOW_SAMPLES)
    assert set(WINDOW_SAMPLES) == {"gap", "gap_fault", "nonfinite"}
    for name, sample in WINDOW_SAMPLES.items():
        req = WindowInferRequest.model_validate(sample)
        prep = prepare_window_graph(req)
        assert prep.topo_order[:2] == ["cpu_clamp", "cpu_relu"] or name == "nonfinite"
        if name in ("gap", "gap_fault"):
            assert prep.output_len["acc_add"] == 8
            assert prep.output_len["cpu_relu"] == 8
        else:
            assert prep.output_len["big_mul"] == 2


def test_openapi_exposes_window_endpoint_and_examples():
    spec = client.get("/openapi.json").json()
    assert "/api/v1/window-infer" in spec["paths"]
    assert "/api/v1/infer_window" in spec["paths"]
    op = spec["paths"]["/api/v1/window-infer"]["post"]
    examples = op["requestBody"]["content"]["application/json"]["examples"]
    assert set(examples) == {"gap", "gap_fault", "nonfinite"}
    # 原有稠密端点的示例集合不受影响
    infer_examples = spec["paths"]["/api/v1/infer"]["post"]["requestBody"][
        "content"
    ]["application/json"]["examples"]
    assert set(infer_examples) == {"mixed", "fault", "cpu"}


def test_window_samples_list_and_demo_endpoints():
    resp = client.get("/api/v1/window-samples")
    assert resp.status_code == 200
    assert set(resp.json()["names"]) == {"gap", "gap_fault", "nonfinite"}

    resp = client.get("/api/v1/window-samples/gap")
    assert resp.status_code == 200
    assert resp.json()["request"]["window"]["start"] == 1000
    assert client.get("/api/v1/window-samples/nope").status_code == 404

    resp = client.post("/api/v1/demo/window/gap")
    assert resp.status_code == 200, resp.text
    assert resp.json()["alignment"] != []

    assert client.post("/api/v1/demo/window/missing").status_code == 404


# ------------------------------------------------- 两路错位缺采（gap 样例）

def test_gap_two_channel_misaligned_nulls_and_values():
    resp = post_window(WINDOW_SAMPLES["gap"])
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert body["window"] == {"start": 1000, "length": 8}
    assert set(body["results"]) == {"cpu_relu", "acc_add"}

    # x 缺槽位 {2,6}（序号 1002/1006）；cpu_relu 只依赖 x
    assert body["results"]["cpu_relu"] == [
        0.0, 0.0, None, 0.5, 1.0, 1.0, None, 0.0
    ]
    # acc_add 还依赖 scale（缺槽位 {1,5}），并集空位 {1,2,5,6}
    assert [i for i, v in enumerate(body["results"]["acc_add"]) if v is None] == [
        1, 2, 5, 6
    ]
    valid_vals = [
        body["results"]["acc_add"][i] for i in (0, 3, 4, 7)
    ]
    np.testing.assert_allclose(valid_vals, [0.1, 1.1, 2.5, -0.8], atol=1e-6)

    align = {a["output"]: a for a in body["alignment"]}
    assert align["cpu_relu"]["null_indexes"] == [2, 6]
    assert align["cpu_relu"]["null_seq"] == [1002, 1006]
    assert align["acc_add"]["null_indexes"] == [1, 2, 5, 6]
    assert align["acc_add"]["null_seq"] == [1001, 1002, 1005, 1006]
    assert align["cpu_relu"]["valid_count"] == 6
    assert align["acc_add"]["valid_count"] == 4

    # 全程 CPU 缺采参考：空位模式 + 数值逐位一致
    ref = body["cpu_reference"]
    assert ref is not None
    assert ref["exact_match"] is True
    assert ref["null_pattern_match"] is True
    assert ref["max_abs_diff"] == 0.0
    assert ref["results"]["cpu_relu"] == body["results"]["cpu_relu"]
    assert ref["results"]["acc_add"] == body["results"]["acc_add"]


def test_gap_copy_accounting_includes_index_bytes():
    resp = post_window(WINDOW_SAMPLES["gap"])
    assert resp.status_code == 200
    ex = resp.json()["execution"]
    cb = ex["copy_bytes"]

    # 三条稀疏通道首次 H2D：
    #  x     k=6 -> 值 6*4=24 + 索引 6*8=48 = 72
    #  scale k=6 -> 24 + 48 = 72
    #  bias  k=8 -> 值 8*4=32 + 索引 8*8=64 = 96
    assert [(c["seq"], c["tensor"], c["bytes"]) for c in ex["copies"]] == [
        (1, "x", 72),
        (2, "scale", 72),
        (3, "bias", 96),
    ]
    assert all(
        c["bytes"] == c["data_bytes"] + c["mask_bytes"] + c["index_bytes"]
        for c in ex["copies"]
    )
    assert cb == {
        "host_to_accel": 240,
        "accel_to_host": 0,
        "total": 240,
        "data_bytes": 80,
        "mask_bytes": 0,
        "index_bytes": 160,
    }
    # 同一镜像只复制一次：没有重复复制
    assert len(ex["copies"]) == 3


def test_gap_cpu_placement_has_zero_cross_end_copies():
    payload = copy.deepcopy(WINDOW_SAMPLES["gap"])
    payload["options"]["placement"] = "cpu"
    resp = post_window(payload)
    assert resp.status_code == 200, resp.text
    ex = resp.json()["execution"]
    assert ex["copies"] == []
    assert ex["copy_bytes"]["total"] == 0
    assert len(ex["cpu_ops"]) == 5
    assert ex["accel_ops"] == []
    # 空位与 auto 运行一致
    auto = post_window(WINDOW_SAMPLES["gap"]).json()
    assert resp.json()["results"] == auto["results"]
    assert resp.json()["cpu_reference"]["exact_match"] is True


def test_gap_float64_index_and_data_bytes():
    payload = copy.deepcopy(WINDOW_SAMPLES["gap"])
    payload["options"]["dtype"] = "float64"
    resp = post_window(payload)
    assert resp.status_code == 200, resp.text
    cb = resp.json()["execution"]["copy_bytes"]
    # x/scale: 6*8 数据 + 6*8 索引 = 96  each；bias: 8*8 + 8*8 = 128
    assert cb["data_bytes"] == 8 * (6 + 6 + 8)  # 160
    assert cb["index_bytes"] == 8 * (6 + 6 + 8)  # 160（索引恒 int64）
    assert cb["mask_bytes"] == 0
    assert cb["total"] == 320
    assert resp.json()["dtype"] == "float64"
    assert resp.json()["cpu_reference"]["exact_match"] is True


# --------------------------------- 部分写入回退（缺口 + 故障）

def test_gap_fault_partial_write_fallback_matches_cpu_and_gap():
    gap_resp = post_window(WINDOW_SAMPLES["gap"])
    fault_resp = post_window(WINDOW_SAMPLES["gap_fault"])
    assert fault_resp.status_code == 200, fault_resp.text
    body = fault_resp.json()
    ex = body["execution"]

    fe = ex["fault"]
    assert fe is not None
    assert fe["node"] == "acc_mul"
    assert fe["written_elements"] == 4
    assert fe["total_elements"] == 8
    assert fe["partial_write_bytes"] == 16  # 4 个 float32 值
    assert fe["recomputed_nodes"] == ["acc_mul", "acc_add"]
    assert set(fe["preserved_nodes"]) == {"cpu_clamp", "cpu_relu", "acc_relu"}
    assert fe["fallback_copy_seqs"] == [3]

    # 失败尝试记录
    assert len(ex["failed_accel_attempts"]) == 1
    failed = ex["failed_accel_attempts"][0]
    assert failed["status"] == "failed_partial"
    assert "4/8" in failed["detail"]

    # 加速端只剩故障点上游 acc_relu；CPU 4 算子（2 ok + 2 recovered）
    assert [o["node"] for o in ex["accel_ops"]] == ["acc_relu"]
    cpu_by_node = {o["node"]: o for o in ex["cpu_ops"]}
    assert cpu_by_node["cpu_clamp"]["status"] == "ok"
    assert cpu_by_node["cpu_relu"]["status"] == "ok"
    assert cpu_by_node["acc_mul"]["status"] == "recovered_cpu"
    assert cpu_by_node["acc_add"]["status"] == "recovered_cpu"
    assert len(ex["cpu_ops"]) == 4

    # 记账：x/scale 稀疏 H2D（72+72=144）+ acc_relu 对齐 D2H（32 值 + 8 掩码 = 40）
    cb = ex["copy_bytes"]
    assert cb == {
        "host_to_accel": 144,
        "accel_to_host": 40,
        "total": 184,
        "data_bytes": 80,
        "mask_bytes": 8,
        "index_bytes": 96,
    }
    d2h = ex["copies"][2]
    assert d2h["seq"] == 3
    assert d2h["tensor"] == "acc_relu"
    assert d2h["direction"] == "accel_to_host"
    assert d2h["due_to_fault"] is True
    assert d2h["data_bytes"] == 32
    assert d2h["mask_bytes"] == 8
    assert d2h["index_bytes"] == 0
    assert d2h["bytes"] == 40

    # 关键一致性：回退后空位与数值 == 无故障缺口运行 == 全程 CPU 参考
    assert body["results"] == gap_resp.json()["results"]
    ref = body["cpu_reference"]
    assert ref["exact_match"] is True
    assert ref["null_pattern_match"] is True
    assert ref["max_abs_diff"] == 0.0
    assert body["alignment"] == gap_resp.json()["alignment"]


def test_gap_fault_via_demo_endpoint():
    resp = client.post("/api/v1/demo/window/gap_fault")
    assert resp.status_code == 200, resp.text
    assert resp.json()["execution"]["fault"]["node"] == "acc_mul"


# ----------------------- 手工构造：两路错位 + 故障合并场景 -----------------------

def _misaligned_payload(with_fault: bool = False):
    payload = {
        "window": {"start": 10, "length": 6},
        "channels": {
            # a 收到槽位 {0,1,3,4,5}，缺槽 2（序号 12）
            "a": {"seq": [10, 11, 13, 14, 15], "values": [-1.0, 2.0, 3.0, -4.0, 5.0]},
            # b 收到槽位 {0,2,3,4}，缺槽 1（序号 11）与槽 5（序号 15）
            "b": {"seq": [10, 12, 13, 14], "values": [2.0, 3.0, 4.0, 5.0]},
        },
        "graph": {
            "nodes": [
                {"id": "r1", "op": "relu", "inputs": ["a"], "device": "auto"},
                {"id": "m", "op": "mul", "inputs": ["r1", "b"], "device": "accel"},
            ],
            "outputs": ["r1", "m"],
        },
        "options": {"dtype": "float32"},
    }
    if with_fault:
        payload["options"]["fault"] = {"node": "m", "partial_elements": 1}
    return payload


def test_two_channel_misaligned_hand_computed():
    resp = post_window(_misaligned_payload())
    assert resp.status_code == 200, resp.text
    body = resp.json()
    # r1 = relu(a)：仅槽 2 缺
    assert body["results"]["r1"] == [0.0, 2.0, None, 3.0, 0.0, 5.0]
    # m = r1*b：两路齐全的槽位仅 {0,3,4}
    assert body["results"]["m"] == [0.0, None, None, 12.0, 0.0, None]
    align = {a["output"]: a for a in body["alignment"]}
    assert align["r1"]["null_seq"] == [12]
    assert align["m"]["null_seq"] == [11, 12, 15]
    assert body["cpu_reference"]["exact_match"] is True
    assert body["cpu_reference"]["null_pattern_match"] is True


def test_two_channel_misaligned_with_partial_write_fallback():
    """同一错位缺口图上注入 m 节点 1/6 部分写入：回退后结果仍与全 CPU 一致。"""
    resp = post_window(_misaligned_payload(with_fault=True))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    ex = body["execution"]

    assert ex["fault"]["node"] == "m"
    assert ex["fault"]["written_elements"] == 1
    assert ex["fault"]["total_elements"] == 6
    assert ex["fault"]["recomputed_nodes"] == ["m"]
    # r1 已完成并保留
    assert "r1" in ex["fault"]["preserved_nodes"]
    cpu_status = {o["node"]: o["status"] for o in ex["cpu_ops"]}
    assert cpu_status.get("m") == "recovered_cpu"

    # 空位与数值不变（与无故障错位运行相同）
    assert body["results"]["r1"] == [0.0, 2.0, None, 3.0, 0.0, 5.0]
    assert body["results"]["m"] == [0.0, None, None, 12.0, 0.0, None]
    ref = body["cpu_reference"]
    assert ref["exact_match"] is True
    assert ref["null_pattern_match"] is True
    assert ref["max_abs_diff"] == 0.0

    # 回退 D2H：m 的输入 r1 若在加速端则产生对齐掩码复制；记账恒等式成立
    cb = ex["copy_bytes"]
    assert cb["total"] == sum(c["bytes"] for c in ex["copies"])
    assert all(
        c["bytes"] == c["data_bytes"] + c["mask_bytes"] + c["index_bytes"]
        for c in ex["copies"]
    )
    assert any(
        c["due_to_fault"] and c["direction"] == "accel_to_host"
        for c in ex["copies"]
    )


# ------------------------------------------------- 非有限结果上报

def test_nonfinite_complete_inputs_reports_output_and_seq():
    resp = post_window(WINDOW_SAMPLES["nonfinite"])
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"] == "non_finite_result"
    occ = body["occurrences"]
    assert len(occ) >= 1
    first = occ[0]
    assert first["output"] == "big_mul"
    assert first["node"] == "big_mul"
    assert first["op"] == "mul"
    assert first["seq"] == 0
    assert first["window_index"] == 0
    assert first["value"] == "inf"
    assert "big_mul" in body["detail"] and "0" in body["detail"]


def test_nonfinite_raised_directly_with_occurrences():
    req = WindowInferRequest.model_validate(WINDOW_SAMPLES["nonfinite"])
    prep = prepare_window_graph(req)
    with pytest.raises(NonFiniteResultError) as excinfo:
        run_window_inference(req, prep)
    occ = excinfo.value.occurrences
    assert any(o.output == "big_mul" and o.seq == 0 for o in occ)


def test_nonfinite_at_missing_slot_becomes_null_not_error():
    """溢出位置若恰好有通道缺采，则按缺采处理为 null，不报非有限。"""
    payload = copy.deepcopy(WINDOW_SAMPLES["nonfinite"])
    # b 只在槽 1（序号 1）收到读数 1.0；槽 0（序号 0）b 缺采
    payload["channels"]["b"] = {"seq": [1], "values": [1.0]}
    resp = post_window(payload)
    assert resp.status_code == 200, resp.text
    result = resp.json()["results"]["big_mul"]
    assert result[0] is None  # 序号 0 缺采
    assert result[1] is not None and np.isfinite(result[1])  # 1e30*1 仍有限
    assert resp.json()["cpu_reference"]["exact_match"] is True


def test_nonfinite_through_alias_path():
    resp = client.post("/api/v1/infer_window", json=WINDOW_SAMPLES["nonfinite"])
    assert resp.status_code == 400
    assert resp.json()["error"] == "non_finite_result"


# ------------------------------------------------- 校验与别名

def test_seq_out_of_window_rejected_400():
    payload = {
        "window": {"start": 1000, "length": 4},
        "channels": {"x": {"seq": [1000, 9999], "values": [1.0, 2.0]}},
        "graph": {"nodes": [{"id": "r", "op": "relu", "inputs": ["x"]}], "outputs": ["r"]},
    }
    resp = post_window(payload)
    assert resp.status_code == 400
    assert resp.json()["error"] == "window_error"
    assert "超出窗口" in resp.json()["detail"]

    req = WindowInferRequest.model_validate(payload)
    with pytest.raises(WindowRequestError, match="超出窗口"):
        run_window_inference(req, prepare_window_graph(req))


def test_duplicate_seq_rejected_400():
    payload = {
        "window": {"start": 0, "length": 4},
        "channels": {"x": {"seq": [0, 0, 1], "values": [1.0, 2.0, 3.0]}},
        "graph": {"nodes": [{"id": "r", "op": "relu", "inputs": ["x"]}], "outputs": ["r"]},
    }
    resp = post_window(payload)
    assert resp.status_code == 400
    assert resp.json()["error"] == "window_error"
    assert "重复" in resp.json()["detail"]


def test_seq_values_length_mismatch_422():
    payload = {
        "window": {"start": 0, "length": 4},
        "channels": {"x": {"seq": [0, 1], "values": [1.0]}},
        "graph": {"nodes": [{"id": "r", "op": "relu", "inputs": ["x"]}], "outputs": ["r"]},
    }
    resp = post_window(payload)
    assert resp.status_code == 422


def test_non_finite_reading_rejected_400():
    import json as json_mod

    payload = {
        "window": {"start": 0, "length": 2},
        "channels": {"x": {"seq": [0, 1], "values": [1.0, float("nan")]}},
        "graph": {"nodes": [{"id": "r", "op": "relu", "inputs": ["x"]}], "outputs": ["r"]},
    }
    # 用原始 JSON 发送 NaN 令牌（标准 JSON 严格序列化不允许 NaN，但线上采集端
    # 可能发出这类浮点标记；服务端必须在对齐校验中拒绝而不是带入计算）
    raw = json_mod.dumps(payload).encode("utf-8")
    resp = client.post(
        WINDOW_PATH, content=raw, headers={"Content-Type": "application/json"}
    )
    assert resp.status_code == 400
    assert resp.json()["error"] == "window_error"
    assert "有限数值" in resp.json()["detail"]

    req = WindowInferRequest.model_validate(payload)
    with pytest.raises(WindowRequestError, match="有限数值"):
        run_window_inference(req, prepare_window_graph(req))


def test_flat_window_fields_and_channel_aliases_accepted():
    payload = {
        "start": 5,
        "length": 3,
        "channels": {"x": {"indices": [5, 7], "readings": [1.0, 3.0]}},
        "graph": {"nodes": [{"id": "r", "op": "relu", "inputs": ["x"]}], "outputs": ["r"]},
    }
    resp = post_window(payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["window"] == {"start": 5, "length": 3}
    assert body["results"]["r"] == [1.0, None, 3.0]
    assert body["alignment"][0]["null_seq"] == [6]


def test_missing_window_descriptor_422():
    payload = {
        "channels": {"x": {"seq": [0], "values": [1.0]}},
        "graph": {"nodes": [{"id": "r", "op": "relu", "inputs": ["x"]}], "outputs": ["r"]},
    }
    resp = post_window(payload)
    assert resp.status_code == 422


def test_graph_bad_reference_maps_to_graph_error_400():
    payload = {
        "window": {"start": 0, "length": 2},
        "channels": {"x": {"seq": [0, 1], "values": [1.0, 2.0]}},
        "graph": {"nodes": [{"id": "r", "op": "relu", "inputs": ["ghost"]}], "outputs": ["r"]},
    }
    resp = post_window(payload)
    assert resp.status_code == 400
    assert resp.json()["error"] == "graph_error"
    assert "不存在" in resp.json()["detail"]


def test_window_docs_page_still_served():
    assert client.get("/docs").status_code == 200
    assert client.get("/health").json()["status"] == "ok"


# --------------------------------- 与稠密 API 对齐

def test_complete_window_matches_dense_infer_results():
    """窗口无缺采时，窗口 API 的数值与原稠密 /api/v1/infer 完全相同。"""
    from app.samples import SAMPLES

    mixed = SAMPLES["mixed"]
    window_payload = {
        "window": {"start": 0, "length": 8},
        "channels": {
            name: {"seq": list(range(8)), "values": values}
            for name, values in mixed["inputs"].items()
        },
        "graph": mixed["graph"],
        "options": mixed["options"],
    }
    w_resp = post_window(window_payload)
    assert w_resp.status_code == 200, w_resp.text
    d_resp = client.post("/api/v1/infer", json=mixed)
    assert d_resp.status_code == 200
    assert w_resp.json()["results"] == d_resp.json()["results"]
    assert w_resp.json()["cpu_reference"]["exact_match"] is True
