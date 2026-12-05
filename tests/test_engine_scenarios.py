"""混合执行、字节记账与中途回退的核心行为测试。"""

import numpy as np
import pytest

from app.engine import run_inference
from app.graph import prepare_graph
from app.samples import SAMPLES
from app.schemas import InferRequest


def run_sample(name: str, mutate=None):
    payload = SAMPLES[name]
    if mutate is not None:
        import copy

        payload = copy.deepcopy(payload)
        mutate(payload)
    req = InferRequest.model_validate(payload)
    prep = prepare_graph(req)
    return run_inference(req, prep), req


# 用 NumPy 独立计算期望值（float32 语义）
X = np.asarray(SAMPLES["mixed"]["inputs"]["x"], dtype=np.float32)
SCALE = np.asarray(SAMPLES["mixed"]["inputs"]["scale"], dtype=np.float32)
BIAS = np.asarray(SAMPLES["mixed"]["inputs"]["bias"], dtype=np.float32)

EXPECTED_CPU_BRANCH = np.maximum(np.minimum(np.maximum(X, np.float32(-1.0)), np.float32(1.0)), np.float32(0.0))
EXPECTED_ACC_BRANCH = (np.maximum(X, np.float32(0.0)) * SCALE + BIAS)


def test_mixed_sample_both_backends_compute_and_matches_cpu():
    resp, _ = run_sample("mixed")
    report = resp.execution

    cpu_nodes = {o.node: o for o in report.cpu_ops}
    accel_nodes = {o.node: o for o in report.accel_ops}

    # clamp 确实在 CPU，且邻接 ReLU 也留在 CPU；加速端跑完整条分支
    assert set(cpu_nodes) == {"cpu_clamp", "cpu_relu"}
    assert cpu_nodes["cpu_clamp"].op == "clamp"
    assert set(accel_nodes) == {"acc_relu", "acc_mul", "acc_add"}
    assert all(o.status == "ok" for o in report.cpu_ops + report.accel_ops)
    assert report.fault is None
    assert report.failed_accel_attempts == []

    # 数值与独立 NumPy 计算一致
    np.testing.assert_array_equal(
        np.asarray(resp.results["cpu_relu"], dtype=np.float32), EXPECTED_CPU_BRANCH
    )
    np.testing.assert_array_equal(
        np.asarray(resp.results["acc_add"], dtype=np.float32), EXPECTED_ACC_BRANCH
    )

    # 必须附带全程 CPU 参考且逐位一致
    assert resp.cpu_reference is not None
    assert resp.cpu_reference.exact_match is True
    assert resp.cpu_reference.max_abs_diff == 0.0

    # 复制字节口径：float32 每个元素 4 字节，样例 n=8 -> 每次 32B
    assert len(report.copies) == 3
    assert all(c.bytes == c.elements * 4 for c in report.copies)
    assert [c.direction for c in report.copies] == [
        "host_to_accel",
        "host_to_accel",
        "host_to_accel",
    ]
    assert report.copy_bytes.host_to_accel == 96
    assert report.copy_bytes.accel_to_host == 0
    assert report.copy_bytes.total == 96


def test_fault_partial_write_then_cpu_fallback_preserves_branch():
    mixed_resp, _ = run_sample("mixed")
    fault_resp, _ = run_sample("fault")
    r = fault_resp.execution

    # 故障事件完整记录
    assert r.fault is not None
    f = r.fault
    assert f.node == "acc_mul"
    assert f.op == "mul"
    assert f.written_elements == 4
    assert f.total_elements == 8
    assert f.partial_write_bytes == 16
    assert f.fallback_device == "cpu"
    assert f.recomputed_nodes == ["acc_mul", "acc_add"]

    # 失败的加速端尝试被单独记录（部分写入）
    assert len(r.failed_accel_attempts) == 1
    failed = r.failed_accel_attempts[0]
    assert failed.node == "acc_mul"
    assert failed.status == "failed_partial"
    assert "4/8" in (failed.detail or "")

    # 成功的加速端算子只剩故障点上游的 acc_relu
    assert {o.node for o in r.accel_ops} == {"acc_relu"}
    assert r.accel_ops[0].status == "ok"

    # CPU 端：无关分支 cpu_clamp/cpu_relu 保持原 ok 记录（未重算），
    # 故障分支 acc_mul/acc_add 以 recovered_cpu 补算
    cpu_by_node = {o.node: o for o in r.cpu_ops}
    assert set(cpu_by_node) == {"cpu_clamp", "cpu_relu", "acc_mul", "acc_add"}
    assert cpu_by_node["cpu_clamp"].status == "ok"
    assert cpu_by_node["cpu_relu"].status == "ok"
    assert cpu_by_node["cpu_clamp"].recovered_from_fault is False
    assert cpu_by_node["cpu_relu"].recovered_from_fault is False
    assert cpu_by_node["acc_mul"].status == "recovered_cpu"
    assert cpu_by_node["acc_add"].status == "recovered_cpu"
    assert cpu_by_node["acc_mul"].recovered_from_fault is True
    assert cpu_by_node["acc_add"].recovered_from_fault is True
    # 每个节点只出现一次 CPU 记录（无关分支没有被重复执行）
    assert len(r.cpu_ops) == 4

    # 保留的已算好结果包含无关 CPU 分支与故障点上游 acc_relu
    assert set(f.preserved_nodes) == {"cpu_clamp", "cpu_relu", "acc_relu"}

    # 回退产生一次 D2H：把 acc_relu 从加速端取回 CPU 补算 acc_mul
    fallback_copies = [c for c in r.copies if c.due_to_fault]
    assert len(fallback_copies) == 1
    fc = fallback_copies[0]
    assert fc.direction == "accel_to_host"
    assert fc.tensor == "acc_relu"
    assert fc.bytes == 32
    assert f.fallback_copy_seqs == [fc.seq]

    # 总记账：正常 H2D x/scale 64B（scale 在故障内核启动前已上载），
    # 回退 D2H acc_relu 32B
    assert r.copy_bytes.host_to_accel == 64
    assert r.copy_bytes.accel_to_host == 32
    assert r.copy_bytes.total == 96
    assert all(c.bytes == c.elements * 4 for c in r.copies)

    # 最终结果与无故障混合运行、与全程 CPU 参考三者完全一致
    assert fault_resp.cpu_reference.exact_match is True
    assert fault_resp.cpu_reference.max_abs_diff == 0.0
    assert fault_resp.results == mixed_resp.results
    np.testing.assert_array_equal(
        np.asarray(fault_resp.results["cpu_relu"], dtype=np.float32),
        EXPECTED_CPU_BRANCH,
    )
    np.testing.assert_array_equal(
        np.asarray(fault_resp.results["acc_add"], dtype=np.float32),
        EXPECTED_ACC_BRANCH,
    )


def test_fault_target_planned_on_cpu_does_not_trigger():
    def mutate(payload):
        payload["options"]["fault"] = {"node": "cpu_clamp", "partial_elements": 2}

    resp, _ = run_sample("mixed", mutate=mutate)
    assert resp.execution.fault is None
    assert resp.execution.failed_accel_attempts == []
    assert any("不会在加速端执行" in note for note in resp.execution.notes)
    assert resp.cpu_reference.exact_match is True
    # clamp 仍只在 CPU 执行一次
    assert [o.node for o in resp.execution.cpu_ops if o.node == "cpu_clamp"]


def test_float64_copy_bytes_use_itemsize():
    def mutate(payload):
        payload["options"]["dtype"] = "float64"

    resp, _ = run_sample("mixed", mutate=mutate)
    assert resp.dtype == "float64"
    assert all(c.bytes == c.elements * 8 for c in resp.execution.copies)
    assert resp.execution.copy_bytes.total == 3 * 8 * 8  # 3 次 * 8 元素 * 8B
    assert resp.cpu_reference.exact_match is True
    # float64 参考值接近数学真值（0.1 不再有 float32 尾差）
    assert resp.cpu_reference.max_abs_diff == 0.0


def test_placement_cpu_mode_has_no_copies_or_accel_ops():
    resp, _ = run_sample("cpu")
    assert resp.execution.accel_ops == []
    assert resp.execution.copies == []
    assert resp.execution.copy_bytes.total == 0
    assert len(resp.execution.cpu_ops) == 5
    assert resp.cpu_reference.exact_match is True


def test_merge_graph_fault_falls_back_through_merge():
    """带汇合节点的图：故障分支下游的 merge 也必须改 CPU，
    而无关 clamp 分支结果保留。"""
    payload = {
        "inputs": {
            "a": [0.0, -1.0, 2.0, -3.0],
            "b": [1.0, 2.0, 3.0, 4.0],
        },
        "graph": {
            "nodes": [
                {"id": "cl", "op": "clamp", "inputs": ["a"], "min": -0.5, "max": 1.5},
                {"id": "cr", "op": "relu", "inputs": ["cl"]},
                {"id": "pr", "op": "relu", "inputs": ["a"]},
                {"id": "pq", "op": "mul", "inputs": ["pr", "b"]},
                {"id": "mg", "op": "add", "inputs": ["cr", "pq"]},
            ],
            "outputs": ["mg", "cr"],
        },
        "options": {"dtype": "float32", "fault": {"node": "pq", "partial_elements": 2}},
    }
    req = InferRequest.model_validate(payload)
    resp = run_inference(req, prepare_graph(req))
    r = resp.execution

    assert r.fault.node == "pq"
    assert set(r.fault.recomputed_nodes) == {"pq", "mg"}
    assert set(r.fault.preserved_nodes) == {"cl", "cr", "pr"}
    cpu_nodes = {o.node: o for o in r.cpu_ops}
    assert cpu_nodes["cl"].status == "ok"
    assert cpu_nodes["cr"].status == "ok"
    assert cpu_nodes["pq"].status == "recovered_cpu"
    assert cpu_nodes["mg"].status == "recovered_cpu"
    assert {o.node for o in r.accel_ops} == {"pr"}
    assert resp.cpu_reference.exact_match is True

    # 独立计算期望 merge
    a = np.asarray(payload["inputs"]["a"], dtype=np.float32)
    b = np.asarray(payload["inputs"]["b"], dtype=np.float32)
    cl = np.clip(a, -np.float32(0.5), np.float32(1.5))
    cr = np.maximum(cl, np.float32(0))
    pr = np.maximum(a, np.float32(0))
    pq = pr * b
    mg = cr + pq
    np.testing.assert_array_equal(
        np.asarray(resp.results["mg"], dtype=np.float32), mg
    )
    np.testing.assert_array_equal(
        np.asarray(resp.results["cr"], dtype=np.float32), cr
    )


def test_explicit_accel_hint_respected_and_accounted():
    payload = {
        "inputs": {"x": [1.0, 2.0, 3.0, 4.0]},
        "graph": {
            "nodes": [
                {"id": "r", "op": "relu", "inputs": ["x"], "device": "accel"},
                {"id": "c", "op": "clamp", "inputs": ["r"], "min": 0.0, "max": 2.0},
            ],
            "outputs": ["c"],
        },
        "options": {"dtype": "float32"},
    }
    # 注意：clamp 的输入 r 被显式放在 accel，clamp 固定 CPU，
    # 因此 r 的输出需要 D2H 复制后再 clamp。
    req = InferRequest.model_validate(payload)
    resp = run_inference(req, prepare_graph(req))
    r = resp.execution
    assert {o.node for o in r.accel_ops} == {"r"}
    assert {o.node for o in r.cpu_ops} == {"c"}
    assert r.copy_bytes.accel_to_host == 16  # 4 * 4B
    assert r.copy_bytes.host_to_accel == 16  # x 上载给 r
    assert resp.cpu_reference.exact_match is True
    np.testing.assert_array_equal(
        np.asarray(resp.results["c"], dtype=np.float32),
        np.asarray([1.0, 2.0, 2.0, 2.0], dtype=np.float32),
    )
