#!/usr/bin/env python3
"""对已启动的服务做端到端实测（仅用标准库）。

用法:
    python3 scripts/verify_http.py [BASE_URL] [SAMPLES_DIR]

默认 BASE_URL=http://127.0.0.1:8000，SAMPLES_DIR=./samples。
校验内容覆盖：/health、/docs、三个内置场景（混合 / 中途回退 / 全 CPU）
以及非法图的 400 映射，并打印两端算子与复制字节摘要。
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
SAMPLES_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "samples"

failures: list[str] = []
checks = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checks
    checks += 1
    mark = "PASS" if cond else "FAIL"
    print(f"[{mark}] {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        failures.append(f"{name}: {detail}")


def http(method: str, path: str, body=None, raw: bytes | None = None, headers=None):
    url = BASE + path
    data = None
    hdrs = headers or {}
    if raw is not None:
        data = raw
        hdrs.setdefault("Content-Type", "application/json")
    elif body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            text = resp.read().decode("utf-8")
            return resp.status, dict(resp.headers), text
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode("utf-8", errors="replace")


def post_file(name: str):
    path = SAMPLES_DIR / f"{name}.json"
    return http("POST", "/api/v1/infer", raw=path.read_bytes())


def main() -> int:
    print(f"== 目标服务: {BASE} ==")

    status, _, text = http("GET", "/health")
    check("GET /health -> 200", status == 200, f"status={status} body={text[:200]}")
    if status == 200:
        health = json.loads(text)
        check("health 声明 cpu 与 sim-accelerator",
              set(health.get("backends", [])) == {"cpu", "sim-accelerator"}, str(health))

    status, _, text = http("GET", "/docs")
    check("GET /docs -> 200 且为 Swagger 页面",
          status == 200 and "swagger" in text.lower(), f"status={status} len={len(text)}")

    status, _, text = http("GET", "/openapi.json")
    check("GET /openapi.json -> 200 且含 infer 路径",
          status == 200 and "/api/v1/infer" in text, f"status={status}")

    # ---------- 正常混合 ----------
    status, _, text = post_file("mixed")
    check("POST /api/v1/infer (mixed) -> 200", status == 200, f"status={status} body={text[:300]}")
    mixed = json.loads(text) if status == 200 else {}
    if mixed:
        ex = mixed["execution"]
        cpu_nodes = [o["node"] for o in ex["cpu_ops"]]
        acc_nodes = [o["node"] for o in ex["accel_ops"]]
        check("mixed: CPU 实际执行 clamp 邻域分支",
              cpu_nodes == ["cpu_clamp", "cpu_relu"], str(cpu_nodes))
        check("mixed: 加速端实际执行 acc 链三个算子",
              acc_nodes == ["acc_relu", "acc_mul", "acc_add"], str(acc_nodes))
        cb = ex["copy_bytes"]
        check("mixed: 跨端复制 96B（3x32 H2D）",
              cb["host_to_accel"] == 96 and cb["accel_to_host"] == 0
              and cb["total"] == 96, str(cb))
        check("mixed: 稠密路径不产生掩码/索引附加字节",
              cb.get("mask_bytes", 0) == 0 and cb.get("index_bytes", 0) == 0,
              str(cb))
        check("mixed: 与全程 CPU 逐位一致",
              mixed["cpu_reference"]["exact_match"] is True,
              f"maxdiff={mixed['cpu_reference']['max_abs_diff']}")
        check("mixed: cpu_relu 数值正确",
              all(abs(v - e) < 1e-6 for v, e in zip(
                  mixed["results"]["cpu_relu"], [0, 0, 0, 0.5, 1, 1, 1, 0])),
              str(mixed["results"]["cpu_relu"]))
        print("  mixed 摘要:", mixed["message"])

    # ---------- 中途回退 ----------
    status, _, text = post_file("fault")
    check("POST /api/v1/infer (fault) -> 200", status == 200, f"status={status} body={text[:300]}")
    fault = json.loads(text) if status == 200 else {}
    if fault:
        ex = fault["execution"]
        fe = ex.get("fault")
        check("fault: 记录 acc_mul 4/8 部分写入",
              fe is not None and fe["node"] == "acc_mul"
              and fe["written_elements"] == 4 and fe["total_elements"] == 8
              and fe["partial_write_bytes"] == 16, str(fe))
        check("fault: 重算节点为 acc_mul, acc_add",
              fe and fe["recomputed_nodes"] == ["acc_mul", "acc_add"],
              str(fe and fe["recomputed_nodes"]))
        check("fault: 无关 CPU 分支已保留",
              fe and {"cpu_clamp", "cpu_relu"} <= set(fe["preserved_nodes"]),
              str(fe and fe["preserved_nodes"]))
        cpu_status = {o["node"]: o["status"] for o in ex["cpu_ops"]}
        check("fault: 无关分支状态仍为 ok，故障分支为 recovered_cpu",
              cpu_status["cpu_clamp"] == "ok" and cpu_status["cpu_relu"] == "ok"
              and cpu_status["acc_mul"] == "recovered_cpu"
              and cpu_status["acc_add"] == "recovered_cpu", str(cpu_status))
        check("fault: 加速端仅 acc_relu 成功，acc_mul 记为 failed_partial",
              [o["node"] for o in ex["accel_ops"]] == ["acc_relu"]
              and len(ex["failed_accel_attempts"]) == 1
              and ex["failed_accel_attempts"][0]["status"] == "failed_partial",
              str([(o["node"], o["status"]) for o in ex["failed_accel_attempts"]]))
        cb = ex["copy_bytes"]
        check("fault: 记账 H2D=64 / D2H=32 / total=96",
              cb["host_to_accel"] == 64 and cb["accel_to_host"] == 32
              and cb["total"] == 96, str(cb))
        check("fault: 回退复制 seq 指向 acc_relu D2H",
              fe and fe["fallback_copy_seqs"] == [3]
              and ex["copies"][2]["tensor"] == "acc_relu"
              and ex["copies"][2]["direction"] == "accel_to_host",
              str(ex["copies"]))
        check("fault: 最终结果与无故障混合运行完全一致",
              fault.get("results") == mixed.get("results"),
              f"fault={fault.get('results')} mixed={mixed.get('results')}")
        check("fault: 与全程 CPU 逐位一致",
              fault["cpu_reference"]["exact_match"] is True,
              f"maxdiff={fault['cpu_reference']['max_abs_diff']}")
        print("  fault 摘要:", fault["message"])

    # ---------- 全 CPU ----------
    status, _, text = post_file("cpu")
    check("POST /api/v1/infer (cpu) -> 200", status == 200, f"status={status}")
    cpu_only = json.loads(text) if status == 200 else {}
    if cpu_only:
        ex = cpu_only["execution"]
        check("cpu: 5 个算子全在 CPU、加速端 0、复制 0",
              len(ex["cpu_ops"]) == 5 and ex["accel_ops"] == []
              and ex["copy_bytes"]["total"] == 0,
              str(ex["copy_bytes"]))
        check("cpu: 参考比对逐位一致", cpu_only["cpu_reference"]["exact_match"] is True)

    # ---------- demo 端点（无请求体） ----------
    status, _, text = http("POST", "/api/v1/demo/fault")
    check("POST /api/v1/demo/fault -> 200 且含回退事件",
          status == 200 and json.loads(text)["execution"]["fault"] is not None,
          f"status={status}")

    # ---------- 错误映射 ----------
    bad = {
        "inputs": {"x": [1.0, 2.0]},
        "graph": {"nodes": [{"id": "r", "op": "relu", "inputs": ["ghost"]}], "outputs": ["r"]},
    }
    status, _, text = http("POST", "/api/v1/infer", body=bad)
    check("非法图 -> 400 graph_error",
          status == 400 and json.loads(text).get("error") == "graph_error",
          f"status={status} body={text[:200]}")

    print(f"\n== {checks - len(failures)}/{checks} 项检查通过 ==")
    if failures:
        print("失败项:")
        for f in failures:
            print(" -", f)
        return 1
    print("端到端实测全部通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
