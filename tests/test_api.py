"""FastAPI 层测试：/docs、OpenAPI、推理与样例端点、错误映射。"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.samples import SAMPLES

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "cpu" in body["backends"] and "sim-accelerator" in body["backends"]


def test_root_index_links():
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["docs"] == "/docs"


def test_docs_page_served():
    resp = client.get("/docs")
    assert resp.status_code == 200
    assert "swagger" in resp.text.lower() or "Swagger UI" in resp.text


def test_openapi_exposes_routes_and_examples():
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    spec = resp.json()
    assert "/api/v1/infer" in spec["paths"]
    assert "/api/v1/demo/{name}" in spec["paths"]
    infer_op = spec["paths"]["/api/v1/infer"]["post"]
    examples = infer_op["requestBody"]["content"]["application/json"]["examples"]
    assert set(examples) == {"mixed", "fault", "cpu"}


def test_samples_list_and_one():
    resp = client.get("/api/v1/samples")
    assert resp.status_code == 200
    assert set(resp.json()["names"]) == {"mixed", "fault", "cpu"}

    resp = client.get("/api/v1/samples/fault")
    assert resp.status_code == 200
    assert resp.json()["request"]["options"]["fault"]["node"] == "acc_mul"

    assert client.get("/api/v1/samples/nope").status_code == 404


def test_post_infer_mixed_via_http():
    resp = client.post("/api/v1/infer", json=SAMPLES["mixed"])
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["request_id"]
    assert body["cpu_reference"]["exact_match"] is True
    report = body["execution"]
    assert {o["node"] for o in report["cpu_ops"]} == {"cpu_clamp", "cpu_relu"}
    assert {o["node"] for o in report["accel_ops"]} == {
        "acc_relu",
        "acc_mul",
        "acc_add",
    }
    assert report["copy_bytes"]["total"] == 96
    assert set(body["results"]) == {"cpu_relu", "acc_add"}


def test_post_infer_fault_via_http():
    resp = client.post("/api/v1/infer", json=SAMPLES["fault"])
    assert resp.status_code == 200, resp.text
    body = resp.json()
    report = body["execution"]
    assert report["fault"]["node"] == "acc_mul"
    assert report["fault"]["written_elements"] == 4
    assert report["fault"]["recomputed_nodes"] == ["acc_mul", "acc_add"]
    assert body["cpu_reference"]["exact_match"] is True
    # 与无故障样例输出一致
    mixed = client.post("/api/v1/infer", json=SAMPLES["mixed"]).json()
    assert body["results"] == mixed["results"]


def test_demo_endpoints():
    for name in ("mixed", "fault", "cpu"):
        resp = client.post(f"/api/v1/demo/{name}")
        assert resp.status_code == 200, resp.text
        assert resp.json()["cpu_reference"]["exact_match"] is True
    assert client.post("/api/v1/demo/missing").status_code == 404


def test_graph_error_maps_to_400():
    bad = {
        "inputs": {"x": [1.0, 2.0]},
        "graph": {
            "nodes": [{"id": "r", "op": "relu", "inputs": ["ghost"]}],
            "outputs": ["r"],
        },
    }
    resp = client.post("/api/v1/infer", json=bad)
    assert resp.status_code == 400
    assert resp.json()["error"] == "graph_error"
    assert "不存在" in resp.json()["detail"]


def test_schema_validation_maps_to_422():
    resp = client.post("/api/v1/infer", json={"inputs": {}, "graph": {"nodes": [], "outputs": []}})
    assert resp.status_code == 422

    bad_value = {
        "inputs": {"x": ["not-a-number"]},
        "graph": {
            "nodes": [{"id": "r", "op": "relu", "inputs": ["x"]}],
            "outputs": ["r"],
        },
    }
    resp = client.post("/api/v1/infer", json=bad_value)
    assert resp.status_code == 422


def test_unknown_op_422():
    payload = {
        "inputs": {"x": [1.0]},
        "graph": {
            "nodes": [{"id": "z", "op": "fft", "inputs": ["x"]}],
            "outputs": ["z"],
        },
    }
    resp = client.post("/api/v1/infer", json=payload)
    assert resp.status_code == 422
