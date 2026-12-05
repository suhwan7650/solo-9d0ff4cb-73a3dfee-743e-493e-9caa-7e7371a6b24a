"""FastAPI 应用入口。

启动：
    uvicorn app.main:app --host 0.0.0.0 --port 8000
或：
    docker compose up --build

交互文档：http://localhost:8000/docs
"""

from __future__ import annotations

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from . import __version__
from .engine import run_inference
from .graph import GraphError, prepare_graph
from .samples import SAMPLE_DESCRIPTIONS, SAMPLES
from .schemas import InferRequest, InferResponse, WindowInferRequest, WindowInferResponse
from .window_engine import (
    NonFiniteResultError,
    WindowRequestError,
    prepare_window_graph,
    run_window_inference,
)
from .window_samples import WINDOW_SAMPLE_DESCRIPTIONS, WINDOW_SAMPLES

app = FastAPI(
    title="边缘盒混合计算图推理服务",
    version=__version__,
    description=(
        "接收带分支的小型一维计算图（add / mul / relu / clamp），"
        "在 **CPU** 与**模拟加速端**之间做成本感知放置、跨端复制字节记账，"
        "并支持加速端部分写入故障后的 CPU 中途回退。\n\n"
        "- `POST /api/v1/infer`：提交稠密一维张量与图（请求体中可直接选择 "
        "mixed / fault / cpu 示例）。\n"
        "- `POST /api/v1/window-infer`：**缺采窗口 API**——接收窗口起始序号/长度、"
        "各通道收到的采样序号与读数和原格式计算图；同一序号所需输入齐全才算结果，"
        "输出按窗口序号排齐、仅缺采传播位置填 `null`；非有限结果报输出名+采样序号；"
        "跨端字节按实际复制量记账（掩码/索引一并计入），支持部分写入回退。"
        "请求体下拉内置 `gap` / `gap_fault` / `nonfinite` 示例。\n"
        "- `POST /api/v1/demo/{name}`：一键运行内置稠密样例（`mixed` / `fault` / `cpu`）。\n"
        "- `POST /api/v1/demo/window/{name}`：一键运行内置缺采窗口样例"
        "（`gap` / `gap_fault` / `nonfinite`）。\n"
        "- `GET /api/v1/samples`、`GET /api/v1/window-samples`：查看内置样例原始请求。\n"
        "- 响应中的 `execution` 给出两端实际执行的算子、逐次跨端复制字节、"
        "故障回退与保留节点；`cpu_reference` 给出全程 CPU 比对结果。"
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


@app.exception_handler(GraphError)
async def graph_error_handler(_request, exc: GraphError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"error": "graph_error", "detail": str(exc)},
    )


@app.exception_handler(WindowRequestError)
async def window_error_handler(_request, exc: WindowRequestError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"error": getattr(exc, "error_code", "window_error"), "detail": str(exc)},
    )


@app.exception_handler(NonFiniteResultError)
async def non_finite_result_handler(
    _request, exc: NonFiniteResultError
) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "error": "non_finite_result",
            "detail": str(exc),
            "occurrences": [item.model_dump() for item in exc.occurrences],
        },
    )


@app.get("/health", tags=["system"], summary="健康检查")
def health() -> dict:
    return {
        "status": "ok",
        "service": "edge-hybrid-infer",
        "version": __version__,
        "backends": ["cpu", "sim-accelerator"],
    }


@app.get("/", tags=["system"], summary="服务索引")
def root() -> dict:
    return {
        "service": "edge-hybrid-infer",
        "version": __version__,
        "docs": "/docs",
        "openapi": "/openapi.json",
        "health": "/health",
        "samples": "/api/v1/samples",
        "demo": "/api/v1/demo/mixed",
        "infer": "/api/v1/infer",
        "window_infer": "/api/v1/window-infer",
        "window_samples": "/api/v1/window-samples",
        "demo_window": "/api/v1/demo/window/gap",
    }


@app.get(
    "/api/v1/samples",
    tags=["samples"],
    summary="列出内置样例",
)
def list_samples() -> dict:
    return {
        "names": sorted(SAMPLES),
        "descriptions": SAMPLE_DESCRIPTIONS,
        "raw": {name: SAMPLES[name] for name in sorted(SAMPLES)},
    }


@app.get(
    "/api/v1/samples/{name}",
    tags=["samples"],
    summary="获取单个内置样例请求体",
)
def get_sample(name: str) -> dict:
    if name not in SAMPLES:
        raise HTTPException(
            status_code=404,
            detail=f"未知样例 {name!r}，可选: {sorted(SAMPLES)}",
        )
    return {"name": name, "description": SAMPLE_DESCRIPTIONS[name], "request": SAMPLES[name]}


@app.post(
    "/api/v1/infer",
    response_model=InferResponse,
    tags=["inference"],
    summary="提交计算图执行混合推理",
)
def infer(
    payload: InferRequest = Body(
        ...,
        openapi_examples={
            "mixed": {
                "summary": "正常混合执行（两端都实际计算）",
                "description": SAMPLE_DESCRIPTIONS["mixed"],
                "value": SAMPLES["mixed"],
            },
            "fault": {
                "summary": "加速端部分写入后中途回退 CPU",
                "description": SAMPLE_DESCRIPTIONS["fault"],
                "value": SAMPLES["fault"],
            },
            "cpu": {
                "summary": "全程 CPU 对照",
                "description": SAMPLE_DESCRIPTIONS["cpu"],
                "value": SAMPLES["cpu"],
            },
        },
    ),
) -> InferResponse:
    prepared = prepare_graph(payload)
    return run_inference(payload, prepared)


@app.post(
    "/api/v1/demo/{name}",
    response_model=InferResponse,
    tags=["samples"],
    summary="一键运行内置样例（无需请求体）",
)
def demo(name: str) -> InferResponse:
    if name not in SAMPLES:
        raise HTTPException(
            status_code=404,
            detail=f"未知样例 {name!r}，可选: {sorted(SAMPLES)}",
        )
    # 复用同一套校验/执行管线
    payload = InferRequest.model_validate(SAMPLES[name])
    prepared = prepare_graph(payload)
    return run_inference(payload, prepared)


# ----------------------------- 缺采窗口 API -----------------------------


@app.get(
    "/api/v1/window-samples",
    tags=["window-missing"],
    summary="列出内置缺采窗口样例",
)
def list_window_samples() -> dict:
    return {
        "names": sorted(WINDOW_SAMPLES),
        "descriptions": WINDOW_SAMPLE_DESCRIPTIONS,
        "raw": {name: WINDOW_SAMPLES[name] for name in sorted(WINDOW_SAMPLES)},
    }


@app.get(
    "/api/v1/window-samples/{name}",
    tags=["window-missing"],
    summary="获取单个缺采窗口样例请求体",
)
def get_window_sample(name: str) -> dict:
    if name not in WINDOW_SAMPLES:
        raise HTTPException(
            status_code=404,
            detail=f"未知窗口样例 {name!r}，可选: {sorted(WINDOW_SAMPLES)}",
        )
    return {
        "name": name,
        "description": WINDOW_SAMPLE_DESCRIPTIONS[name],
        "request": WINDOW_SAMPLES[name],
    }


@app.post(
    "/api/v1/window-infer",
    response_model=WindowInferResponse,
    tags=["window-missing"],
    summary="采样窗口缺采对齐推理（缺采位置输出 null，非有限报输出名+序号）",
)
@app.post(
    "/api/v1/infer_window",
    response_model=WindowInferResponse,
    tags=["window-missing"],
    summary="采样窗口缺采对齐推理（/api/v1/window-infer 的下划线别名）",
)
def window_infer(
    payload: WindowInferRequest = Body(
        ...,
        openapi_examples={
            "gap": {
                "summary": "含缺口样例：两路错位缺采，空位按窗口序号排齐",
                "description": WINDOW_SAMPLE_DESCRIPTIONS["gap"],
                "value": WINDOW_SAMPLES["gap"],
            },
            "gap_fault": {
                "summary": "缺口 + 加速端部分写入后 CPU 回退",
                "description": WINDOW_SAMPLE_DESCRIPTIONS["gap_fault"],
                "value": WINDOW_SAMPLES["gap_fault"],
            },
            "nonfinite": {
                "summary": "输入齐全但溢出：400 报输出名与采样序号",
                "description": WINDOW_SAMPLE_DESCRIPTIONS["nonfinite"],
                "value": WINDOW_SAMPLES["nonfinite"],
            },
        },
    ),
) -> WindowInferResponse:
    prepared = prepare_window_graph(payload)
    return run_window_inference(payload, prepared)


@app.post(
    "/api/v1/demo/window/{name}",
    response_model=WindowInferResponse,
    tags=["window-missing"],
    summary="一键运行内置缺采窗口样例（无需请求体）",
)
def demo_window(name: str) -> WindowInferResponse:
    if name not in WINDOW_SAMPLES:
        raise HTTPException(
            status_code=404,
            detail=f"未知窗口样例 {name!r}，可选: {sorted(WINDOW_SAMPLES)}",
        )
    payload = WindowInferRequest.model_validate(WINDOW_SAMPLES[name])
    prepared = prepare_window_graph(payload)
    return run_window_inference(payload, prepared)
