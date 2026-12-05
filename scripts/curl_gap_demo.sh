#!/usr/bin/env bash
# 用与 Dockerfile 相同的启动命令在本机拉起 uvicorn（端口默认 8000，与
# docker-compose.yml 的端口映射一致），然后用 curl 从 /docs/OpenAPI 与
# 新的缺采窗口 API 实操含缺口样例。输出人类可读存档。
# 用法: bash scripts/curl_gap_demo.sh [PORT]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PORT="${1:-8000}"
BASE="http://127.0.0.1:${PORT}"

if [ -d /tmp/pylibs ] && ! python3 -c "import fastapi" 2>/dev/null; then
  export PYTHONPATH="/tmp/pylibs${PYTHONPATH:+:$PYTHONPATH}"
fi

echo "### 启动命令（与 Dockerfile CMD 一致）: uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"
python3 -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT}" > /tmp/edge-window-uvicorn.log 2>&1 &
UVI_PID=$!
cleanup() { kill "${UVI_PID}" 2>/dev/null || true; wait "${UVI_PID}" 2>/dev/null || true; }
trap cleanup EXIT

for i in $(seq 1 40); do
  if curl -s -o /dev/null "${BASE}/health"; then
    echo "uvicorn 已就绪 (pid=${UVI_PID})"
    break
  fi
  sleep 0.5
  if ! kill -0 "${UVI_PID}" 2>/dev/null; then
    echo "uvicorn 启动失败，日志:" >&2
    cat /tmp/edge-window-uvicorn.log >&2
    exit 1
  fi
done

section() { echo; echo "### $*"; }

section "1) GET /health"
curl -s "${BASE}/health"; echo

section "2) GET /docs（Swagger 页面）"
DOCS_HTTP=$(curl -s -o /tmp/docs.html -w '%{http_code}' "${BASE}/docs")
echo "HTTP ${DOCS_HTTP}, $(wc -c < /tmp/docs.html) bytes; swagger marker: $(grep -oi 'swagger' /tmp/docs.html | head -1 || true)"

section "3) GET /openapi.json：新路由与 gap 示例"
curl -s "${BASE}/openapi.json" -o /tmp/openapi.json
python3 - <<'PY'
import json
spec = json.load(open("/tmp/openapi.json"))
paths = [p for p in ("/api/v1/window-infer", "/api/v1/infer_window",
                     "/api/v1/demo/window/{name}", "/api/v1/window-samples")
         if p in spec["paths"]]
print("window paths present:", paths)
examples = spec["paths"]["/api/v1/window-infer"]["post"]["requestBody"][
    "content"]["application/json"]["examples"]
print("window-infer examples:", sorted(examples))
print("gap example window:", examples["gap"]["value"]["window"])
PY

section "4) GET /api/v1/window-samples（内置缺口样例清单）"
curl -s "${BASE}/api/v1/window-samples" | python3 -c "import json,sys; d=json.load(sys.stdin); print('names:', d['names'])"

section "5) POST /api/v1/window-infer <- samples/gap.json（两路错位缺采）"
curl -s -X POST "${BASE}/api/v1/window-infer" -H 'Content-Type: application/json' \
  --data @samples/gap.json | python3 scripts/show_response.py

section "6) POST /api/v1/window-infer <- samples/gap_fault.json（缺口 + 部分写入回退）"
curl -s -X POST "${BASE}/api/v1/window-infer" -H 'Content-Type: application/json' \
  --data @samples/gap_fault.json | python3 scripts/show_response.py

section "7) POST /api/v1/window-infer <- samples/nonfinite.json（齐全但溢出 -> 400）"
curl -s -w '\nHTTP %{http_code}\n' -X POST "${BASE}/api/v1/window-infer" \
  -H 'Content-Type: application/json' --data @samples/nonfinite.json

section "8) 序号越界 -> 400 window_error"
curl -s -w '\nHTTP %{http_code}\n' -X POST "${BASE}/api/v1/window-infer" \
  -H 'Content-Type: application/json' \
  -d '{"window":{"start":1000,"length":4},"channels":{"x":{"seq":[1000,9999],"values":[1,2]}},"graph":{"nodes":[{"id":"r","op":"relu","inputs":["x"]}],"outputs":["r"]}}'

section "9) POST /api/v1/demo/window/gap（无需请求体的一键样例）"
curl -s -X POST "${BASE}/api/v1/demo/window/gap" | python3 -c \
  "import json,sys; b=json.load(sys.stdin); print(b['message']); print('results:', json.dumps(b['results'], ensure_ascii=False))"

echo
echo "### curl 缺口样例实操完成；uvicorn 日志见 /tmp/edge-window-uvicorn.log"
