#!/usr/bin/env bash
# 本地完整验证：pytest 单元/API 测试 + 启动 uvicorn + 端到端 HTTP 校验。
# 用法: bash scripts/verify.sh [PORT]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PORT="${1:-8000}"
BASE="http://127.0.0.1:${PORT}"

# 若依赖装在 /tmp/pylibs（无系统 pip 的沙箱），自动加入 PYTHONPATH
if [ -d /tmp/pylibs ] && ! python3 -c "import fastapi" 2>/dev/null; then
  export PYTHONPATH="/tmp/pylibs${PYTHONPATH:+:$PYTHONPATH}"
fi

echo "== [1/4] pytest =="
python3 -m pytest tests

echo "== [2/4] 启动 uvicorn (端口 ${PORT}) =="
python3 -m uvicorn app.main:app --host 127.0.0.1 --port "${PORT}" > /tmp/edge-uvicorn.log 2>&1 &
UVI_PID=$!
cleanup() { kill "${UVI_PID}" 2>/dev/null || true; }
trap cleanup EXIT

for i in $(seq 1 40); do
  if python3 -c "import urllib.request,sys; urllib.request.urlopen('${BASE}/health', timeout=1)" 2>/dev/null; then
    echo "uvicorn 已就绪 (pid=${UVI_PID})"
    break
  fi
  sleep 0.5
  if ! kill -0 "${UVI_PID}" 2>/dev/null; then
    echo "uvicorn 启动失败，日志:" >&2
    cat /tmp/edge-uvicorn.log >&2
    exit 1
  fi
done

echo "== [3/4] 端到端 HTTP 校验（稠密 infer/demo） =="
python3 scripts/verify_http.py "${BASE}" "${ROOT}/samples"

echo "== [4/4] 缺采窗口 API HTTP 校验（错位缺采 / 部分写入回退 / 非有限上报） =="
python3 scripts/verify_window_http.py "${BASE}" "${ROOT}/samples"

echo "全部验证完成。uvicorn 日志见 /tmp/edge-uvicorn.log"
