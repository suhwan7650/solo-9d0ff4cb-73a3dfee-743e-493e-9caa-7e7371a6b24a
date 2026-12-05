#!/usr/bin/env python3
"""把 /api/v1/infer 的响应压缩成人类可读摘要（从 stdin 读 JSON）。"""

import json
import sys

body = json.load(sys.stdin)
ex = body.get("execution", {})
print("request_id:", body.get("request_id"), "| dtype:", body.get("dtype"))
if body.get("window"):
    print("window:", body["window"])
    for a in body.get("alignment", []):
        print(f"  alignment {a['output']:10s} valid={a['valid_count']} "
              f"null={a['null_count']} null_seq={a['null_seq']}")
print("message:", body.get("message"))
print("results:", json.dumps(body.get("results"), ensure_ascii=False))
print("topo order:", ex.get("order"))
print("planned placement:")
for p in ex.get("placement", []):
    print(f"  - {p['node']:10s} {p['op']:6s} -> {p['planned_device']:5s}"
          f"{' [pinned]' if p['pinned'] else ''}")
print("cpu_ops:", [(o["node"], o["op"], o["status"]) for o in ex.get("cpu_ops", [])])
print("accel_ops:", [(o["node"], o["op"], o["status"]) for o in ex.get("accel_ops", [])])
print("failed_attempts:", [(o["node"], o["status"], o["detail"]) for o in ex.get("failed_accel_attempts", [])])
print("copies:")
for c in ex.get("copies", []):
    flag = " [fallback]" if c.get("due_to_fault") else ""
    print(f"  #{c['seq']} {c['direction']:14s} {c['tensor']:10s} {c['bytes']}B{flag}")
print("copy_bytes:", ex.get("copy_bytes"))
print("fault:", json.dumps(ex.get("fault"), ensure_ascii=False))
print("preserved:", ex.get("preserved_nodes"))
print("notes:", ex.get("notes"))
ref = body.get("cpu_reference")
if ref:
    print("cpu_reference: exact_match=%s allclose=%s max_abs_diff=%s"
          % (ref["exact_match"], ref["allclose"], ref["max_abs_diff"]))
