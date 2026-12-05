#!/usr/bin/env python3
"""缺采窗口 API 的真实服务端到端实测（仅用标准库）。

用法:
    python3 scripts/verify_window_http.py [BASE_URL] [SAMPLES_DIR]

默认 BASE_URL=http://127.0.0.1:8000，SAMPLES_DIR=./samples。
覆盖：
- /openapi.json 暴露 /api/v1/window-infer 与别名 /api/v1/infer_window；
- samples/gap.json：两路错位缺采的 null 排齐、数值、掩码/索引字节记账、
  与全程 CPU 参考逐位一致；
- samples/gap_fault.json：部分写入回退后空位/数值与 gap 完全一致，
  回退 D2H 复制计入掩码字节；
- samples/nonfinite.json：输入齐全但溢出 -> 400 non_finite_result，
  响应含输出名与采样序号；
- 序号越界 -> 400 window_error；demo/window/gap 一键样例。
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


def http(method: str, path: str, body=None, raw: bytes | None = None):
    url = BASE + path
    data = None
    headers = {}
    if raw is not None:
        data = raw
        headers["Content-Type"] = "application/json"
    elif body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def post_file(name: str, path: str = "/api/v1/window-infer"):
    return http("POST", path, raw=(SAMPLES_DIR / f"{name}.json").read_bytes())


def main() -> int:
    print(f"== 缺采窗口 API 目标服务: {BASE} ==")

    status, text = http("GET", "/health")
    check("GET /health -> 200", status == 200, f"status={status}")

    status, text = http("GET", "/openapi.json")
    check("openapi 含 /api/v1/window-infer 与 /api/v1/infer_window",
          status == 200 and "/api/v1/window-infer" in text
          and "/api/v1/infer_window" in text, f"status={status}")

    # ---------------- gap：两路错位缺采 ----------------
    status, text = post_file("gap")
    check("POST /api/v1/window-infer (gap) -> 200", status == 200,
          f"status={status} body={text[:300]}")
    gap = json.loads(text) if status == 200 else {}
    if gap:
        check("gap: 回显窗口 start=1000 length=8",
              gap.get("window") == {"start": 1000, "length": 8}, str(gap.get("window")))

        cpu_relu = gap["results"]["cpu_relu"]
        acc_add = gap["results"]["acc_add"]
        check("gap: cpu_relu 仅槽位 2/6 为 null",
              cpu_relu == [0.0, 0.0, None, 0.5, 1.0, 1.0, None, 0.0]
              or all(
                  (v is None and i in (2, 6))
                  or (v is not None and abs(v - e) < 1e-6)
                  for i, (v, e) in enumerate(zip(
                      cpu_relu, [0, 0, 0, 0.5, 1, 1, 0, 0]))
              ), str(cpu_relu))
        check("gap: acc_add 空位恰为槽位 {1,2,5,6}",
              [i for i, v in enumerate(acc_add) if v is None] == [1, 2, 5, 6],
              str(acc_add))
        check("gap: acc_add 有效槽数值正确",
              all(abs(v - e) < 1e-6 for v, e in zip(
                  [acc_add[i] for i in (0, 3, 4, 7)],
                  [0.1, 1.1, 2.5, -0.8])), str(acc_add))

        align = {a["output"]: a for a in gap["alignment"]}
        check("gap: alignment 报出全局缺采序号",
              align["cpu_relu"]["null_seq"] == [1002, 1006]
              and align["acc_add"]["null_seq"] == [1001, 1002, 1005, 1006],
              str(align))

        ex = gap["execution"]
        cb = ex["copy_bytes"]
        check("gap: 跨端总字节 240（按实际复制载荷）",
              cb["total"] == 240 and cb["host_to_accel"] == 240
              and cb["accel_to_host"] == 0, str(cb))
        check("gap: 索引字节计入 160（x/scale 各 48 + bias 64），掩码 0",
              cb["index_bytes"] == 160 and cb["mask_bytes"] == 0
              and cb["data_bytes"] == 80, str(cb))
        check("gap: 每笔复制 bytes == data+mask+index",
              all(c["bytes"] == c["data_bytes"] + c["mask_bytes"] + c["index_bytes"]
                  for c in ex["copies"]), str(ex["copies"]))
        c1 = ex["copies"][0]
        check("gap: 首笔 x 稀疏 H2D = 24B 读数 + 48B 索引 = 72B",
              c1["tensor"] == "x" and c1["direction"] == "host_to_accel"
              and c1["data_bytes"] == 24 and c1["index_bytes"] == 48
              and c1["bytes"] == 72, str(c1))
        check("gap: 两端算子集合符合混合放置",
              [o["node"] for o in ex["cpu_ops"]] == ["cpu_clamp", "cpu_relu"]
              and [o["node"] for o in ex["accel_ops"]] == ["acc_relu", "acc_mul", "acc_add"],
              str([(o["node"], o["device"]) for o in ex["cpu_ops"] + ex["accel_ops"]]))
        ref = gap.get("cpu_reference") or {}
        check("gap: 与全程 CPU 空位+数值逐位一致",
              ref.get("exact_match") is True and ref.get("null_pattern_match") is True
              and ref.get("max_abs_diff") == 0.0, str(ref.get("max_abs_diff")))
        print("  gap 摘要:", gap["message"])

    # ---------------- gap_fault：部分写入回退 ----------------
    status, text = post_file("gap_fault")
    check("POST /api/v1/window-infer (gap_fault) -> 200", status == 200,
          f"status={status} body={text[:300]}")
    fault = json.loads(text) if status == 200 else {}
    if fault:
        ex = fault["execution"]
        fe = ex.get("fault")
        check("gap_fault: 记录 acc_mul 4/8 部分写入",
              fe is not None and fe["node"] == "acc_mul"
              and fe["written_elements"] == 4 and fe["total_elements"] == 8
              and fe["partial_write_bytes"] == 16, str(fe))
        check("gap_fault: 重算 acc_mul, acc_add；保留 cpu_clamp/cpu_relu/acc_relu",
              fe and fe["recomputed_nodes"] == ["acc_mul", "acc_add"]
              and {"cpu_clamp", "cpu_relu", "acc_relu"} <= set(fe["preserved_nodes"]),
              str(fe and (fe["recomputed_nodes"], fe["preserved_nodes"])))
        cb = ex["copy_bytes"]
        check("gap_fault: 记账 H2D=144 / D2H=40 / total=184",
              cb["host_to_accel"] == 144 and cb["accel_to_host"] == 40
              and cb["total"] == 184, str(cb))
        check("gap_fault: 回退 D2H acc_relu 含 32B 值 + 8B 掩码 = 40B",
              len(ex["copies"]) == 3 and ex["copies"][2]["seq"] == 3
              and ex["copies"][2]["tensor"] == "acc_relu"
              and ex["copies"][2]["direction"] == "accel_to_host"
              and ex["copies"][2]["due_to_fault"] is True
              and ex["copies"][2]["data_bytes"] == 32
              and ex["copies"][2]["mask_bytes"] == 8
              and ex["copies"][2]["bytes"] == 40
              and fe and fe["fallback_copy_seqs"] == [3], str(ex["copies"]))
        check("gap_fault: 明细合计 值80 + 掩码8 + 索引96 = 184",
              cb["data_bytes"] == 80 and cb["mask_bytes"] == 8
              and cb["index_bytes"] == 96
              and cb["data_bytes"] + cb["mask_bytes"] + cb["index_bytes"] == cb["total"],
              str(cb))
        check("gap_fault: 结果空位与数值和无故障 gap 完全相等",
              fault.get("results") == gap.get("results"),
              f"fault={fault.get('results')} gap={gap.get('results')}")
        ref = fault.get("cpu_reference") or {}
        check("gap_fault: 与全程 CPU 空位+数值逐位一致",
              ref.get("exact_match") is True and ref.get("null_pattern_match") is True
              and ref.get("max_abs_diff") == 0.0, str(ref.get("max_abs_diff")))
        print("  gap_fault 摘要:", fault["message"])

    # ---------------- nonfinite：齐全但非有限 ----------------
    status, text = post_file("nonfinite")
    check("POST /api/v1/window-infer (nonfinite) -> 400", status == 400,
          f"status={status} body={text[:300]}")
    nf = json.loads(text) if status == 400 else {}
    occ = nf.get("occurrences") or []
    check("nonfinite: error=non_finite_result 且报出输出名 big_mul 与序号 0",
          nf.get("error") == "non_finite_result"
          and any(o.get("output") == "big_mul" and o.get("seq") == 0
                  and o.get("window_index") == 0 for o in occ),
          str(nf)[:300])

    # ---------------- 别名路径 ----------------
    status, text = post_file("gap", path="/api/v1/infer_window")
    check("别名 POST /api/v1/infer_window (gap) -> 200 且结果一致",
          status == 200 and json.loads(text).get("results") == gap.get("results"),
          f"status={status}")

    # ---------------- 序号越界 -> 400 window_error ----------------
    bad = {
        "window": {"start": 1000, "length": 4},
        "channels": {"x": {"seq": [1000, 9999], "values": [1.0, 2.0]}},
        "graph": {"nodes": [{"id": "r", "op": "relu", "inputs": ["x"]}], "outputs": ["r"]},
    }
    status, text = http("POST", "/api/v1/window-infer", body=bad)
    check("序号越界 -> 400 window_error",
          status == 400 and json.loads(text).get("error") == "window_error",
          f"status={status} body={text[:200]}")

    # ---------------- demo 一键样例 ----------------
    status, text = http("POST", "/api/v1/demo/window/gap")
    check("POST /api/v1/demo/window/gap -> 200 且含 alignment",
          status == 200 and json.loads(text).get("alignment") is not None,
          f"status={status} body={text[:200]}")
    status, _ = http("POST", "/api/v1/demo/window/missing")
    check("未知窗口 demo -> 404", status == 404, f"status={status}")

    print(f"\n== {checks - len(failures)}/{checks} 项窗口 HTTP 检查通过 ==")
    if failures:
        print("失败项:")
        for f in failures:
            print(" -", f)
        return 1
    print("缺采窗口端到端实测全部通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
