# 边缘盒混合计算图推理服务（FastAPI + NumPy + Docker Compose）

边缘盒上的模型图包含加速器不支持的算子（本例为 **clamp 限幅**）时，服务把
**CPU** 与**模拟加速端**组成混合执行后端：接收带分支的小型一维计算图和一维
张量，支持逐元素 **add / mul / relu / clamp**；clamp 固定由 CPU 执行，其邻近
算子按邻域亲和策略留在 CPU 以减少跨端复制；模拟加速端在某节点**只写了部分
输出就报错**时，故障节点及其下游分支自动改用 CPU 完成，而**无关分支已经算好
的结果原样保留**。最终输出与全程 CPU 执行**逐位一致**；响应中给出两端实际执行
的算子清单和跨端复制字节数。

**v1.1 新增「缺采窗口 API」 `POST /api/v1/window-infer`**：面向车间边缘盒收到
漏采传感器数据的场景，接收采样窗口起始序号与长度、各通道实际收到的采样序号
和读数、以及**原格式计算图**；同一窗口序号所需输入齐全时算子才在该处出结果，
各路输出按窗口序号排齐、**只有受缺采传播影响的位置填 `null`**；输入齐全却算出
NaN/Inf 时返回 400 并**报出输出名与采样序号**；加速端部分写入后沿用既有回退
规则，缺口结果的空位与数值同全 CPU 执行逐位一致；跨端字节按**实际复制量**
报告，传输的**掩码（bool，1B/槽）或序号索引（int64，8B/条）一并计入**。
内置 `gap`（两路错位缺采）、`gap_fault`（缺口+部分写入回退）、`nonfinite`
（溢出上报）三个 `/docs` 示例与 `samples/gap{,_fault,}.json`。

- 技术栈：FastAPI 0.165 · Uvicorn · NumPy 2.4 · Pydantic v2 · pytest
- 启动方式：`docker compose up --build`，然后打开 <http://localhost:8000/docs>
- 本地实测：**54 个 pytest 用例全部通过**（原 30 + 缺采窗口 24）；对真实
  uvicorn 进程的 HTTP 端到端检查：稠密管线 **26 项**、缺采窗口管线 **28 项**
  全部通过（记录见 `verification/window-verify.log`、
  `verification/curl-gap-demo.log`，原始基线存档见 `verification/`）。

---

## 1. 需求对照

| 需求 | 落地位置 | 说明 |
| --- | --- | --- |
| FastAPI + NumPy 接收带分支小图与一维张量 | `app/main.py`、`app/schemas.py`、`app/graph.py` | Pydantic 校验请求；图引用、arity、形状、环、输出均校验 |
| 逐元素 add / mul / relu / clamp | `app/ops.py` | CPU 与模拟加速端、CPU 参考共用同一套 NumPy 语义 |
| 内置 CPU 与模拟加速端，样例让两端都实际计算 | `app/backends.py`、`app/samples.py`、`samples/*.json` | `mixed` 样例：CPU 执行 clamp+邻接 ReLU（2 算子），加速端执行 ReLU→Mul→Add（3 算子） |
| clamp 由 CPU 执行，邻近算子可留 CPU 减复制 | `app/planner.py` | clamp 硬钉 CPU；与 clamp 直接相邻的 auto 节点邻域亲和到 CPU；其余节点成本枚举择优 |
| 加速端部分输出后报错 → CPU 完成，保留无关分支 | `app/backends.py`（故障）、`app/engine.py`（回退） | 部分写入异常携带已写元素数；故障节点+全部下游进入 CPU 回退集；故障前完成的节点结果缓存复用、不重算 |
| 最终输出与全程 CPU 一致 | `app/engine.py::run_cpu_reference` | 每次请求独立跑一遍全 CPU 参考，响应 `cpu_reference` 给出 `exact_match` 与 `max_abs_diff` |
| API 附上两端实际执行算子及跨端复制字节数 | `app/schemas.py::ExecutionReport` | `cpu_ops` / `accel_ops` / `failed_accel_attempts` / `copies` / `copy_bytes`，每笔复制含方向、张量、字节、是否回退触发 |
| Docker Compose 启动，`/docs` 演示 | `Dockerfile`、`docker-compose.yml` | 含 healthcheck；`/docs` 为 FastAPI Swagger，请求体下拉内置 mixed/fault/cpu 三个示例；新端点下拉内置 gap/gap_fault/nonfinite |
| **缺采窗口 API：窗口起止+长度、各通道序号/读数、原格式图** | `app/schemas.py::WindowInferRequest`、`app/window_engine.py::prepare_window_graph`、`app/main.py::/api/v1/window-infer` | 图复用原 `GraphSpec` 与全部校验；窗口 `{start,length}` 也接受顶层 `start/length`，通道序号/读数列接受 `indices/readings` 等别名，另挂 `/api/v1/infer_window` 别名 |
| **同序号输入齐全算子才出结果；输出按窗口排齐，仅缺采位置 null** | `app/window_engine.py::align_channels/finalize_masked_output` | 每张量带 `data[L]+valid[L]` 掩码；算子结果掩码=全部输入掩码之交；输出数组长度恒为窗口长度，空位 JSON `null`，`alignment` 另给 `null_indexes/null_seq` |
| **输入齐全却非有限 → 报输出名+采样序号** | `app/window_engine.py::NonFiniteResultError`、`main.py` 异常处理 | 算子后扫描 `valid & ~isfinite`，映射到受影响图输出；HTTP 400 `non_finite_result` + `occurrences[{output,node,op,seq,window_index,value}]`；溢出警告已抑制，该类位置绝不填 null |
| **窗口路径部分写入沿用原回退，空位/数值与全 CPU 一致** | `app/window_engine.py::WindowHybridEngine` | 与稠密引擎同计划/同故障语义：故障节点+下游 CPU 回退、已完成节点保留；独立 `run_window_cpu_reference` 做掩码参考，响应 `cpu_reference.exact_match/null_pattern_match` |
| **按实际复制量报告跨端字节，掩码/索引计入** | `app/schemas.py::CopyRecord/CopyBytesSummary`、`window_engine.ensure` | 稀疏通道 H2D 计 `读数 k·itemsize + 索引 k·8(int64)`；对齐张量跨端计 `值 L·itemsize + 掩码 L·1(bool)`；`bytes=data_bytes+mask_bytes+index_bytes`，汇总含三项明细 |
| 收尾核对、实测混合与中途回退、写明实现/验证/余项 | `tests/`、`scripts/`、`verification/`、本文件第 7–10 节 | 所有结论均有实际运行输出支撑 |

## 2. 架构与执行流程

```
HTTP POST /api/v1/infer (InferRequest)
        │
        ▼
 prepare_graph()        校验输入/引用/arity/clamp 参数/等长/环/输出，稳定拓扑序
        │
        ▼
 plan_placement()       clamp→CPU 硬约束；clamp 邻域→CPU 亲和；
        │                其余自由节点枚举成本模型（计算代价 + 复制代价）
        ▼
 HybridEngine.run()      按拓扑序执行：
        │  · 每个逻辑张量有规范持有者（CPU/accel）+ 按设备镜像缓存
        │  · ensure(tid, device) 缺镜像时复制并记一笔 CopyRecord（字节=n*itemsize）
        │  · CPU 后端：NumPy 直接计算（clamp 的唯一执行端 / 回退端）
        │  · 模拟加速端：NumPy“设备缓冲”，支持 add/mul/relu；
        │      命中 fault 配置时只写前 k 个元素 → 抛 PartialWriteError
        │  · 捕获故障：记录 failed_partial；故障节点+下游标记 CPU 回退；
        │      故障节点立即 CPU 补算（输入按需 D2H/H2D，复制标 due_to_fault）；
        │      无关分支已完成结果保留，主循环继续
        ▼
 run_cpu_reference()    全新数组、全 CPU、同算子同 dtype → 逐位比对
        │
        ▼
 InferResponse          results + execution（算子/复制/故障/放置）+ cpu_reference
```

缺采窗口 API（`POST /api/v1/window-infer`，详见第 10 节）在同一套图校验、
放置、后端与回退规则上增加一层**窗口掩码执行**：稀疏 `(seq,values)` 对齐为
`(data[L], valid[L])` → 算子按输入掩码之交逐槽出结果（缺采传播为 null）→
非有限槽位上报输出名+序号 → 跨端载荷按“值缓冲+掩码 / 稀疏读数+索引”实际
复制量记账 → 同样的部分写入回退与全 CPU 掩码参考比对。

关键文件：

```
/workspace
├── app/
│   ├── main.py        # FastAPI 路由、异常处理、/docs 与 OpenAPI 示例、demo 端点
│   ├── schemas.py     # 稠密 + 缺采窗口请求/响应模型、算子/复制/故障/报告模型
│   ├── graph.py       # 图校验、拓扑排序、长度推导、下游集合
│   ├── ops.py         # add/mul/relu/clamp 的 NumPy 语义（三端共用）
│   ├── backends.py    # CpuBackend 与 SimulatedAccelerator（含部分写入故障）
│   ├── planner.py     # 放置策略：硬约束 + 邻域亲和 + 成本枚举/坐标下降
│   ├── engine.py      # 稠密混合执行、镜像缓存、复制记账、故障回退、CPU 参考比对
│   ├── window_engine.py  # 缺采窗口：序号对齐/掩码传播/非有限上报/窗口混合引擎/
│   │                     #   掩码+索引字节记账/同规则回退/窗口 CPU 参考比对
│   ├── samples.py      # 内置稠密 mixed / fault / cpu 样例
│   └── window_samples.py  # 内置缺采 gap / gap_fault / nonfinite 样例
├── samples/           # 与内置样例一致的 JSON 请求体，供 curl / 脚本使用
│   ├── mixed.json  fault.json  cpu.json
│   └── gap.json  gap_fault.json  nonfinite.json   # 缺采窗口 API 请求体
├── tests/             # 54 个 pytest 用例（图校验 12 / 稠密引擎 7 / HTTP API 11 /
│                      #   缺采窗口 24）
├── scripts/
│   ├── verify.sh            # 一键：pytest + 启动 uvicorn + 稠密 26 项 + 窗口 28 项 HTTP
│   ├── verify_http.py       # 稠密管线端到端断言（纯 stdlib）
│   ├── verify_window_http.py# 缺采窗口管线端到端断言（错位缺采/回退/非有限/记账）
│   ├── curl_gap_demo.sh     # 用 Dockerfile 同款命令起服务并 curl 实操 gap 样例
│   └── show_response.py     # 响应摘要工具（兼容窗口 alignment）
├── verification/      # 实测存档：verify-run.log、curl-demo.log（基线）、
│                      #   window-verify.log（54 测试 + 26+28 HTTP）、curl-gap-demo.log
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pytest.ini
└── README.md
```

## 3. 快速开始

### 3.1 Docker Compose（题目要求的启动方式）

```bash
cd /workspace
docker compose up --build          # 首次构建约 1–3 分钟（拉 python:3.11-slim + 装依赖）
# 看到 "Uvicorn running on http://0.0.0.0:8000" 后：
#   交互文档： http://localhost:8000/docs
#   健康检查： http://localhost:8000/health
```

在 `/docs` 页面：

1. 找到 **`POST /api/v1/demo/{name}`**，点 **Try it out**，把 `name` 填成
   `mixed` → **Execute**，即可看到两端都实际计算的混合执行报告；再试 `fault`
   可看中途回退。该端点不需要请求体。
2. 或展开 **`POST /api/v1/infer`**，请求体下拉中有三个预置示例：
   `mixed`（正常混合）、`fault`（部分写入回退）、`cpu`（全程 CPU 对照），
   直接 **Execute**。
3. **含缺口样例（本次新增）**：展开 **`POST /api/v1/window-infer`**
   （标签 `window-missing`），请求体下拉选择 **`gap`** → **Execute**：
   可看到 `cpu_relu` 在采样序号 1002/1006 为 `null`、`acc_add` 在
   1001/1002/1005/1006 为 `null`，以及含索引/掩码明细的复制记账；
   再选 **`gap_fault`** 可看缺口叠加部分写入回退（空位与数值同 gap）；
   选 **`nonfinite`** 会得到 400 `non_finite_result`（输出名 `big_mul` +
   序号 0）。也可直接调无需请求体的 **`POST /api/v1/demo/window/gap`**。
4. 也可以用 curl：

```bash
curl -s http://localhost:8000/health

# 原稠密管线
curl -s -X POST http://localhost:8000/api/v1/infer \
  -H 'Content-Type: application/json' \
  --data @samples/mixed.json | python3 -m json.tool
curl -s -X POST http://localhost:8000/api/v1/infer \
  -H 'Content-Type: application/json' \
  --data @samples/fault.json | python3 -m json.tool

# 缺采窗口管线：两路错位缺采 / 缺口+部分写入回退 / 非有限上报
curl -s -X POST http://localhost:8000/api/v1/window-infer \
  -H 'Content-Type: application/json' \
  --data @samples/gap.json | python3 scripts/show_response.py
curl -s -X POST http://localhost:8000/api/v1/window-infer \
  -H 'Content-Type: application/json' \
  --data @samples/gap_fault.json | python3 scripts/show_response.py
curl -s -X POST http://localhost:8000/api/v1/window-infer \
  -H 'Content-Type: application/json' \
  --data @samples/nonfinite.json | python3 -m json.tool
bash scripts/curl_gap_demo.sh 8000     # 一键复现上面的 /docs+curl 实操存档

docker compose logs -f edge-infer   # 看日志
docker compose down                 # 停止
```

Compose 内置 healthcheck（每 5s 打 `/health`），端口映射 `8000:8000`。

### 3.2 本地直接运行（无 Docker 时的等价方式）

```bash
python3 -m pip install -r requirements.txt
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

一键自测（会自动跑全部 pytest、拉起临时 uvicorn、执行稠密 26 项 + 缺采窗口
28 项 HTTP 断言并关闭服务；依赖若装在 `/tmp/pylibs` 会自动加入 `PYTHONPATH`）：

```bash
bash scripts/verify.sh            # 默认 8000 端口
bash scripts/verify.sh 8011       # 指定端口
```

只跑缺采窗口的真实 HTTP 断言（服务需已启动）：

```bash
python3 scripts/verify_window_http.py http://127.0.0.1:8000 samples
```

> 本交付沙箱本身没有 Docker 二进制/守护进程且非 root（v1.1 已关闭沙箱复核
> 仍无任何容器运行时；见第 9 节“余项”），因此 Docker 路径未能在沙箱内实际
> build；但锁定依赖已在同一 Python 3.11（与 `python:3.11-slim` 同小版本）
> 上安装，54 个 pytest 与两套真实 uvicorn HTTP 校验（26+28 项）全部通过，
> 并以 Dockerfile 同款 CMD 在 8000 端口完成 `/docs` 缺口样例 curl 实操，
> `docker-compose.yml` 已通过 YAML 解析校验。

## 4. 请求图格式

```json
{
  "inputs": {
    "x":     [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, -0.5],
    "scale": [1.0, 2.0, 0.5, 3.0, 2.0, 1.0, 0.25, 4.0],
    "bias":  [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]
  },
  "graph": {
    "nodes": [
      {"id": "cpu_clamp", "op": "clamp", "inputs": ["x"], "min": -1.0, "max": 1.0, "device": "auto"},
      {"id": "cpu_relu",  "op": "relu",  "inputs": ["cpu_clamp"], "device": "auto"},
      {"id": "acc_relu",  "op": "relu",  "inputs": ["x"], "device": "auto"},
      {"id": "acc_mul",   "op": "mul",   "inputs": ["acc_relu", "scale"], "device": "auto"},
      {"id": "acc_add",   "op": "add",   "inputs": ["acc_mul", "bias"], "device": "auto"}
    ],
    "outputs": ["cpu_relu", "acc_add"]
  },
  "options": {
    "dtype": "float32",
    "placement": "auto",
    "fault": {"node": "acc_mul", "partial_elements": 4},
    "include_cpu_reference": true
  }
}
```

约定：

- `inputs` 是命名的**非空一维有限数值张量**，请求开始时位于 CPU 主机内存；
  节点 `inputs` 引用输入名或前置节点 `id`；节点 id 不得与输入同名。
- `add`/`mul` 必须恰好 2 个等长输入；`relu`/`clamp` 恰好 1 个；`clamp` 必须给
  `min`/`max` 且 `min <= max`。图必须无环，`outputs` 必须是已定义节点。
  非法图返回 **400 `graph_error`**；schema 不合法返回 **422**。
- `options.dtype`：`float32`（默认，复制按 4 字节/元素）或 `float64`（8 字节）。
- `options.placement`：`auto`（默认混合放置）或 `cpu`（全程 CPU）。
- 每个节点可选 `device: "auto"|"cpu"|"accel"` 显式提示；clamp 指定 accel 会被
  拒绝（400）。
- `options.fault`（可选）：`{node, partial_elements?}` 指定加速端故障节点与故障前
  实际写入元素数（缺省为 `ceil(n/2)`）。故障目标若被策略规划到 CPU，则故障不会
  触发，响应 `execution.notes` 会说明。

响应核心字段：

- `results`：输出节点的最终张量（JSON 数组；float32 值以其加宽后的 Python
  float 表示，如 `0.10000000149011612`，数值比较以 `cpu_reference` 为准）。
- `execution.placement`：每个节点的**计划设备**与可读原因、是否硬钉。
- `execution.cpu_ops` / `accel_ops`：两端**实际成功执行**的算子
  （节点、算子、元素数、输出字节、状态 `ok`/`recovered_cpu`）。
- `execution.failed_accel_attempts`：加速端失败尝试（`failed_partial`，含
  “写入 k/n”明细）。
- `execution.copies`：每笔跨端复制 `{seq, tensor, direction, bytes, elements,
  reason, due_to_fault}`；`copy_bytes` 汇总 H2D/D2H/total。
- `execution.fault`：故障事件（写入量、部分写入字节、重算节点、保留节点、
  回退复制序号）。
- `cpu_reference`：独立全 CPU 参考结果、`exact_match`（逐位）、`allclose`、
  `max_abs_diff`。

## 5. 放置与跨端复制口径

放置是确定性、可解释的三层策略（`app/planner.py`）：

1. **硬约束**：`clamp` → CPU（模拟加速端算子集仅 add/mul/relu）；显式
   `device` 提示被尊重。
2. **clamp 邻域亲和**：与 clamp 直接相邻（其输入生产者或直接消费者）的 auto
   节点放 CPU —— 对应“限幅由 CPU 执行，邻近算子也可以留在 CPU，减少跨端复制”。
3. **成本择优**：剩余自由节点枚举全部 `cpu/accel` 分配（≤16 个自由节点；
   更大图退化为确定性坐标下降），最小化
   `Σ 计算速率×元素数 + 0.5×Σ 复制元素数`（计算速率：CPU add/mul=1.0、
   relu=0.6、clamp=1.5；加速端 add/mul=0.18、relu=0.12）。同分时优先复制字节
   更少、再优先 CPU。

复制记账与引擎实际传输严格一致：每个逻辑张量有一个规范生产端，`ensure`
按 `(张量, 目标设备)` 缓存镜像，**同一镜像只复制一次**；字节数为
`ndarray.nbytes = 元素数 × itemsize`（不含驱动/协议开销）。故障回退中为把
加速端结果取回 CPU 而发生的复制带 `due_to_fault=true`。

内置 `mixed` 样例的实际放置与记账（n=8, float32）：

| 节点 | 算子 | 计划/实际设备 | 说明 |
| --- | --- | --- | --- |
| `cpu_clamp` | clamp | CPU（硬钉） | 加速端不支持限幅 |
| `cpu_relu` | relu | CPU（邻域亲和） | 紧邻 clamp，省去 clamp 输出跨端 |
| `acc_relu` | relu | 加速端 | 消费主机输入 `x`：H2D 32B（复制 #1） |
| `acc_mul` | mul | 加速端 | 消费 `acc_relu`(端内) 与 `scale`：H2D 32B（#2） |
| `acc_add` | add | 加速端 | 消费 `acc_mul`(端内) 与 `bias`：H2D 32B（#3） |

合计 **H2D 96B / D2H 0B / 共 96B**；CPU 实际 2 算子、加速端实际 3 算子。

## 6. 中途回退的实际行为（`fault` 样例）

请求在 `acc_mul` 注入“只写 4/8 个元素即报错”。实测时间线（存档于
`verification/curl-demo.log`）：

1. 拓扑序 `cpu_clamp → cpu_relu → acc_relu → acc_mul → acc_add`。
2. `cpu_clamp`、`cpu_relu` 在 CPU 正常完成（无关分支，结果缓存）。
3. `acc_relu` 在加速端成功（`x` H2D 32B，复制 #1）。
4. `acc_mul` 启动前把 `scale` 上载加速端（H2D 32B，复制 #2）；内核只写入
   前 4 个元素（部分写入 **16B**）后抛
   `AcceleratorPartialWriteError`，失败尝试记入 `failed_accel_attempts`。
5. 引擎把 `acc_mul` 及其全部下游 `{acc_add}` 标记为 CPU 回退分支；
   故障前已完成的 `[cpu_clamp, cpu_relu, acc_relu]` 列入
   `fault.preserved_nodes`，**不重算**。
6. `acc_mul` 立即在 CPU 补算：其输入 `acc_relu` 规范结果在加速端，触发
   **D2H 32B（复制 #3，`due_to_fault=true`，`fallback_copy_seqs=[3]`）**；
   `scale` 规范在主机，直接使用。随后 `acc_add` 在 CPU 补算（状态
   `recovered_cpu`）。
7. 最终记账：H2D 64B + D2H 32B = **96B**；CPU 成功 4 算子
   （`cpu_clamp/cpu_relu` 为 `ok`，`acc_mul/acc_add` 为 `recovered_cpu`），
   加速端成功 1 算子（`acc_relu`）。
8. 输出 `cpu_relu` 与 `acc_add` 与无故障 `mixed` 响应**完全相等**，并与独立
   全 CPU 参考**逐位一致**（`exact_match=true, max_abs_diff=0.0`）。

测试还覆盖了带汇合节点的图（故障分支下游 merge 一并回退、无关 clamp 分支
保留）、故障目标在 CPU 时不触发并给 note、float64 字节口径、显式设备提示等。

## 7. 验证结果（实测）

运行环境：Linux 6.8 / x86_64，Python 3.11.2；依赖按 `requirements.txt` 锁定版本
安装（FastAPI 0.165.1、Uvicorn 0.55.0、NumPy 2.4.6、Pydantic 2.14.4、
pytest 9.2.0、httpx 0.29.0）。

### 7.1 自动化测试

```bash
$ PYTHONPATH=/tmp/pylibs python3 -m pytest tests
......................................................                   [100%]
54 passed, 2 warnings in 1.40s
```

（在装有锁定依赖的 Python 3.11 环境中；`scripts/verify.sh` 内部会自动把
`/tmp/pylibs` 加入 `PYTHONPATH`。）

- `tests/test_graph_validation.py`（12 例）：样例拓扑、未知引用、未知输出、
  环、clamp 参数、arity、同名冲突、长度不一致、clamp 指定 accel 拒绝、
  空输入、故障节点不存在、样例 JSON 安全。
- `tests/test_engine_scenarios.py`（7 例）：混合样例两端算子集合与数值、
  96B 记账口径、故障回退全链路断言（事件/状态/保留/重算/回退复制/三方结果
  一致）、CPU 目标故障不触发、float64 字节、cpu 模式零复制、汇合图回退、
  显式 accel 提示下的 D2H。
- `tests/test_api.py`（11 例）：`/health`、`/docs`、`/openapi.json` 示例、
  样例端点、`/api/v1/infer` 经 HTTP 的 mixed/fault、demo 端点、400/422 映射、
  未知算子 422。
- `tests/test_window.py`（**24 例，v1.1 新增**）：三个内置窗口样例结构与
  OpenAPI 示例、窗口样例/demo 端点；**两路错位缺采** gap 的 null 槽位/全局
  序号/有效数值/alignment；gap 掩码+索引记账精确字节（240B 口径）；CPU
  放置零复制；float64 字节；**gap_fault 部分写入回退**全链路（事件/重算/
  保留/`[3]` 回退 D2H 含 32B 值+8B 掩码/184B 明细/与 gap 结果及 CPU 参考
  三方一致）；手工小图上的两路错位 + `m` 节点 1/6 部分写入合并场景；
  非有限 400 上报输出名+序号（含直调异常与别名路径）；溢出槽恰好缺采时
  落 null；序号越界/重复/非有限读数 400、seq-values 等长 422；扁平
  `start/length` 与 `indices/readings` 别名；缺窗口描述 422；坏图引用
  400；无缺采窗口与稠密 `/api/v1/infer` 结果逐值相同；别名路径
  `/api/v1/infer_window`。

### 7.2 真实服务端到端（uvicorn + HTTP，非 TestClient）

```bash
$ bash scripts/verify.sh 8001
== [1/3] pytest ==            30 passed
== [2/3] 启动 uvicorn ==       uvicorn 已就绪
== [3/3] 端到端 HTTP 校验 ==
[PASS] GET /health -> 200
[PASS] GET /docs -> 200 且为 Swagger 页面
[PASS] POST /api/v1/infer (mixed) -> 200
[PASS] mixed: CPU 实际执行 clamp 邻域分支            cpu_nodes == [cpu_clamp, cpu_relu]
[PASS] mixed: 加速端实际执行 acc 链三个算子
[PASS] mixed: 跨端复制 96B（3x32 H2D）
[PASS] mixed: 与全程 CPU 逐位一致
[PASS] fault: 记录 acc_mul 4/8 部分写入（partial_write_bytes=16）
[PASS] fault: 重算节点为 acc_mul, acc_add
[PASS] fault: 无关 CPU 分支已保留（cpu_clamp, cpu_relu）
[PASS] fault: 记账 H2D=64 / D2H=32 / total=96
[PASS] fault: 回退复制 seq #3 为 acc_relu D2H
[PASS] fault: 最终结果与无故障混合运行完全一致
[PASS] fault: 与全程 CPU 逐位一致
[PASS] cpu: 5 个算子全在 CPU、加速端 0、复制 0
[PASS] POST /api/v1/demo/fault -> 200 且含回退事件
[PASS] 非法图 -> 400 graph_error
== 25/25 项检查通过 ==
```

完整输出：`verification/verify-run.log`；curl 实操存档：
`verification/curl-demo.log`（含 `/docs` HTTP 200、三个场景的完整响应摘要、
400 响应）。

### 7.3 关键数值核对（样例，float32，n=8）

- CPU 分支输出 `cpu_relu = [0, 0, 0, 0.5, 1, 1, 1, 0]`（clamp 到 [-1,1] 后
  ReLU）。
- 加速/回退分支输出
  `acc_add = [0.1, -0.2, 0.3, 1.1, 2.5, 1.4, 1.45, -0.8]`
  （JSON 中为 float32 加宽表示，如 `1.399999976158142`）。
- 三条执行路径（混合无故障 / 混合带故障回退 / 全程 CPU）输出相同，
  `cpu_reference.exact_match=true`、`max_abs_diff=0.0`。

### 7.4 缺采窗口 API 实测（v1.1，真实 uvicorn + HTTP）

`bash scripts/verify.sh 8011` 一次跑完 54 个 pytest、拉起真实 uvicorn 并执行
两套纯 stdlib HTTP 断言，完整存档 `verification/window-verify.log`：

- 稠密管线 `scripts/verify_http.py`：**26/26 通过**（原 25 项 + 新增
  “稠密路径无掩码/索引附加字节”）。
- 缺采窗口管线 `scripts/verify_window_http.py`：**28/28 通过**，关键实测：

```
[PASS] gap: cpu_relu 仅槽位 2/6 为 null
[PASS] gap: acc_add 空位恰为槽位 {1,2,5,6}
[PASS] gap: alignment 报出全局缺采序号
       cpu_relu null_seq=[1002,1006]；acc_add null_seq=[1001,1002,1005,1006]
[PASS] gap: 跨端总字节 240（按实际复制载荷）
       copy_bytes={H2D 240, D2H 0, total 240, data 80, mask 0, index 160}
[PASS] gap: 每笔复制 bytes == data+mask+index
       #1 x  72B = 24B 读数(6×4) + 48B 索引(6×8)
       #2 scale 72B = 24 + 48；#3 bias 96B = 32(8×4) + 64(8×8)
[PASS] gap: 与全程 CPU 空位+数值逐位一致（exact_match=true, max_abs_diff=0）
[PASS] gap_fault: 记录 acc_mul 4/8 部分写入（partial_write_bytes=16）
[PASS] gap_fault: 重算 acc_mul, acc_add；保留 cpu_clamp/cpu_relu/acc_relu
[PASS] gap_fault: 记账 H2D=144 / D2H=40 / total=184
       #3 D2H acc_relu 40B = 32B 值(8×4) + 8B 掩码(8×1)，due_to_fault=true
       明细 data 80 + mask 8 + index 96 = 184
[PASS] gap_fault: 结果空位与数值和无故障 gap 完全相等
[PASS] gap_fault: 与全程 CPU 空位+数值逐位一致
[PASS] nonfinite: -> 400 non_finite_result，occurrences 含
       {output:"big_mul", seq:0, window_index:0, value:"inf"}
[PASS] 别名 /api/v1/infer_window (gap) -> 200 且结果一致
[PASS] 序号越界 -> 400 window_error
[PASS] POST /api/v1/demo/window/gap -> 200 且含 alignment
== 28/28 项窗口 HTTP 检查通过 ==
```

另外用 **Dockerfile 中同款启动命令** `uvicorn app.main:app --host 0.0.0.0
--port 8000` 起服务，按题目要求从 `/docs`/OpenAPI 核对新端点与 `gap`
示例并实操全部样例，curl 存档见 `verification/curl-gap-demo.log`
（`/docs` HTTP 200 且为 Swagger 页面；OpenAPI 含 4 个 window 路径与
`gap/gap_fault/nonfinite` 三个示例；9 个实操段落全部符合预期；服务日志
无 Traceback）。

## 8. 改动核对

本次在初始基线提交（`002e9e7 initial: platform archive`，工作区初始为空）
之上新增完整服务，未修改既有跟踪文件；新增内容：

- 应用代码：`app/__init__.py`、`app/schemas.py`、`app/graph.py`、
  `app/ops.py`、`app/backends.py`、`app/planner.py`、`app/engine.py`、
  `app/samples.py`、`app/main.py`
- 部署：`Dockerfile`、`docker-compose.yml`、`.dockerignore`、`requirements.txt`
- 测试与脚本：`tests/test_graph_validation.py`、`tests/test_engine_scenarios.py`、
  `tests/test_api.py`、`pytest.ini`、`scripts/verify.sh`、
  `scripts/verify_http.py`、`scripts/show_response.py`
- 样例与证据：`samples/{mixed,fault,cpu}.json`、
  `verification/{verify-run,curl-demo}.log`、`README.md`、`.gitignore`

核对方式：`git status --short` 查看未跟踪文件；`python3 -m pytest tests` 与
`bash scripts/verify.sh` 复跑均为绿；所有临时调试文件与后台服务已清理/停止
（8000/8001 端口已确认关闭）。按约定**未自动创建 git commit**；如需提交，
建议信息：`feat: FastAPI+NumPy 混合推理服务（CPU/模拟加速端、复制记账、中途回退、Compose）`。

### 8.1 v1.1 缺采窗口增量（本次需求）

在上述基线之上**新增**（不改动既有 `/api/v1/infer` 契约与 30 个基线用例的
断言口径，仅给 `CopyRecord`/`CopyBytesSummary` 增加带默认值的明细字段）：

- 新增应用模块：`app/window_engine.py`（窗口对齐、掩码传播、非有限扫描与
  异常、`WindowHybridEngine`、窗口 CPU 参考与比对、响应组装）、
  `app/window_samples.py`（`gap`/`gap_fault`/`nonfinite` 内置样例）。
- 修改应用代码：`app/schemas.py`（`WindowSpec/ChannelSamples/WindowInferRequest/
  WindowAlignment/NonFiniteOccurrence/WindowCpuReference/WindowInferResponse`；
  `CopyRecord` 增 `data_bytes/mask_bytes/index_bytes`；`CopyBytesSummary`
  增同名汇总）、`app/main.py`（`/api/v1/window-infer` + 别名
  `/api/v1/infer_window`、`/api/v1/window-samples[/{name}]`、
  `/api/v1/demo/window/{name}`、`window_error`/`non_finite_result` 处理器、
  `/docs` OpenAPI 三个示例、索引链接）、`app/ops.py`（算子计算抑制
  overflow/invalid 警告，非有限由窗口引擎显式扫描上报；语义不变）、
  `app/__init__.py`（版本 1.1.0）。
- 新增样例与证据：`samples/gap.json`、`samples/gap_fault.json`、
  `samples/nonfinite.json`（由 `app/window_samples.py` 同一份数据生成）、
  `tests/test_window.py`（24 例）、`scripts/verify_window_http.py`（28 项
  HTTP 断言）、`scripts/curl_gap_demo.sh`（curl 实操存档脚本）、
  `verification/window-verify.log`、`verification/curl-gap-demo.log`。
- 修改脚本/文档：`scripts/verify.sh`（pytest 全量 + 两套 HTTP 校验）、
  `scripts/verify_http.py`（适配复制汇总新字段的子集断言，新增 1 项）、
  `scripts/show_response.py`（打印 window/alignment）、本 README。
- **未改** `docker-compose.yml`、`Dockerfile`、`requirements.txt`：新代码
  全部在 `app/` 内，镜像 `COPY app ./app` 自动包含；依赖无新增
  （`AliasChoices/model_validator` 均为已锁定 Pydantic 2.14 能力）。

核对命令与结果：`PYTHONPATH=/tmp/pylibs python3 -m pytest tests` →
**54 passed**；`bash scripts/verify.sh 8011` → 基线 HTTP **26/26**、
窗口 HTTP **28/28**；`bash scripts/curl_gap_demo.sh 8000` → 9 段 curl
实操全部符合预期；复跑后 8000/8011 端口与临时 uvicorn 进程均已清理。

## 9. 设计取舍与余项

1. **Docker 未在本沙箱实跑（v1.1 复核仍如此）**：沙箱内（含关闭沙箱的复核）
   没有 `docker`/`docker-compose`/`podman`/`containerd` 等运行时二进制、
   无 `/var/run/docker.sock`，当前用户 uid=1001 非 root、无 sudo，因此无法执行
   `docker compose build/up`。已做的替代验证：`docker-compose.yml` 通过 PyYAML
   解析（服务 `edge-infer`，端口/healthcheck 符合预期）；`Dockerfile` 基于官方
   `python:3.11-slim`，`requirements.txt` 锁定的全部版本已在本机
   Python 3.11.2 + Linux x86_64 安装到 `/tmp/pylibs` 并跑通 **54 个测试**与
   **26+28 项真实 HTTP 检查**；且用 Dockerfile 的**同款 CMD**
   `uvicorn app.main:app --host 0.0.0.0 --port 8000` 实际起服务，从 `/docs`
   对应 OpenAPI 核对新端点与 `gap` 示例并完成 curl 实操
   （`verification/curl-gap-demo.log`）。**建议在具备 Docker 的环境执行
   `docker compose up --build` 做最终冒烟**，访问 `/docs` →
   `POST /api/v1/window-infer` 选 `gap`/`gap_fault`，以及 `demo/mixed`、`demo/fault`。
2. **模拟加速端是进程内 NumPy 仿真**：它真实维护“设备缓冲”和部分写入语义，
   但不模拟真实加速器的内核时延、驱动调用、DMA 对齐与显存容量；复制字节按
   `ndarray.nbytes` 计，是逻辑传输字节（每元素 4/8 字节；窗口掩码按 bool
   1 字节/槽、采样序号索引按 int64 8 字节/条），不含协议开销。窗口管线把
   稀疏通道入口建模为“读数列 + 序号索引列”跨端、把对齐中间张量建模为
   “值缓冲 + 有效性掩码”跨端，两类载荷都在 `ensure` 中真实 `.copy()` 并按
   nbytes 计入 `CopyRecord`。接入真实后端时只需实现与
   `SimulatedAccelerator.run` 同构的接口并在跨设备处接入真实拷贝计数。
3. **放置成本模型是启发式**：速率/复制权重为可解释的相对常数，枚举最优只在
   本模型意义下成立；节点很多（>16 个自由节点）时使用坐标下降局部最优。
   对放置有确定要求的调用方可在节点上用 `device` 显式指定（样例策略本身已通过
   邻域规则保证 clamp 分支留 CPU、独立长链上加速端）。
4. **故障注入是请求级开关**：通过 `options.fault` 指定节点与写入量，便于
   `/docs` 演示和自动化测试；没有做随机故障/多节点连续故障。当前回退粒度为
   “故障节点 + 其全部下游”，粒度简单可证；该规则在稠密与缺采窗口两条管线中
   完全同构，`gap_fault` 已验证缺口空位不被回退改变、结果与全 CPU 逐位一致。
   更细的“仅重算故障节点、下游尽量留在加速端”可作为后续增强（引擎的镜像与
   记账已支持按节点动态选设备）。
5. **`/docs` 的 Swagger UI 静态资源默认从 jsDelivr CDN 加载**：若部署网络
   完全离线，Swagger 页面样式/脚本可能加载失败，但 `/openapi.json` 与所有
   API 本身不受影响；需要离线文档时可把 swagger-ui-dist 静态文件 vendoring
   进镜像并用自定义 `/docs` 路由挂载。
6. **范围限制**：仅支持一维张量与等长逐元素运算（不支持广播、二维/高维、
   其他算子如 matmul/conv）；服务无状态、无鉴权与持久化，面向边缘演示与
   验证场景。窗口长度上限 100000，通道序号须落在窗口内且同通道不重复。
7. **API 命名兼容性**：新端点主路径为 `/api/v1/window-infer`，并提供下划线
   别名 `/api/v1/infer_window`；窗口描述接受嵌套 `window:{start,length}` 或
   顶层 `start/length`；通道序号列接受 `seq/sequence/indices/index` 等别名、
   读数列接受 `values/readings/data` 等别名（见 `app/schemas.py` 的
   `AliasChoices`）。若对接方有既定路径/字段名，按同一模式再加别名即可，
   执行与记账逻辑无需改动。
8. **非有限结果采用 400 硬上报而非写 null**：按需求“只有受缺采影响的位置
   填 null”，输入齐全下的 NaN/Inf（典型为 float32 溢出）不进入结果数组，
   而是返回 `non_finite_result` 及 `output+seq` 明细；若后续希望改为
   “200 + 错误报告字段 + 该位置置空”，可在 `run_window_inference` 中
   `build_non_finite_occurrences` 之后调整策略，掩码与扫描机制已就位。

---

## 10. 缺采窗口 API 规格（v1.1 新增）

### 10.1 请求体（`POST /api/v1/window-infer`）

```json
{
  "window": {"start": 1000, "length": 8},
  "channels": {
    "x":     {"seq": [1000, 1001, 1003, 1004, 1005, 1007],
              "values": [-2.0, -1.0, 0.5, 1.0, 2.0, -0.5]},
    "scale": {"seq": [1000, 1002, 1003, 1004, 1006, 1007],
              "values": [1.0, 0.5, 3.0, 2.0, 0.25, 4.0]},
    "bias":  {"seq": [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007],
              "values": [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]}
  },
  "graph": { "nodes": [ /* 与 /api/v1/infer 完全同格式 */ ],
             "outputs": ["cpu_relu", "acc_add"] },
  "options": {"dtype": "float32", "placement": "auto",
              "fault": null, "include_cpu_reference": true}
}
```

约定：

- 槽位 `i ∈ [0, length)` 对应全局采样序号 `start + i`；通道 `seq` 中每个
  序号必须落在 `[start, start+length-1]` 且同通道不重复，`seq` 与 `values`
  等长、读数有限；违反返回 **400 `window_error`**，结构非法（长度不一致等）
  返回 **422**，图非法返回 **400 `graph_error`**（与原端点同一处理器）。
- `channels` 的键就是图中输入引用的通道名；图中节点/算子/clamp/环/输出校验、
  拓扑排序、放置策略与 `/api/v1/infer` 共用同一套代码（图准备时以长度 L 的
  占位稠密输入推导等长）。
- 通道允许空 `seq/values`（该通道整窗缺采，所有依赖它的输出全 null）。

### 10.2 对齐与 null 传播语义

每个逻辑张量表示为 `(data[L], valid[L])`：通道在收到序号的槽位落值并置
`valid=true`，其余槽位 `valid=false`（数据缓冲置 0 占位）。节点在槽位 i
出结果**当且仅当**其全部输入在 i 都有效；输出掩码为输入掩码之交，无效槽位
序列化为本输出数组中的 `null`。由于算子全为逐元素、无跨槽运算，某输出在
槽位 i 有效 ⇔ 所有喂到该输出的通道在 i 都有采样。

上例（两路错位缺采）的实测空位：

| 输出 | 依赖通道 | null 槽位 | null 全局序号 | 有效数值（float32） |
| --- | --- | --- | --- | --- |
| `cpu_relu` | x | `[2,6]` | `[1002,1006]` | `[0,0,_,0.5,1,1,_,0]`（`_`=null） |
| `acc_add` | x, scale, bias | `[1,2,5,6]` | `[1001,1002,1005,1006]` | 槽 0/3/4/7 = `0.1 / 1.1 / 2.5 / -0.8` |

响应 `alignment` 逐输出给出 `valid_count/null_count/null_indexes/null_seq`；
`results` 数组长度恒为 `window.length`，null 只出现在缺采传播位置。

### 10.3 非有限结果上报

算子计算后，对每个节点扫描 `out_valid & ~isfinite(out_data)`；若该节点能
到达某个图输出，则按 `(output, seq)` 去重生成 `occurrences`，请求返回：

```json
HTTP 400
{"error": "non_finite_result",
 "detail": "以下输出在输入齐全的采样序号上算出非有限结果：big_mul@seq0",
 "occurrences": [{"output": "big_mul", "node": "big_mul", "op": "mul",
                  "seq": 0, "window_index": 0, "value": "inf"}]}
```

`value` 为 `nan/inf/-inf`。内置 `nonfinite` 样例（`1e30*1e30`，float32
溢出）即此路径；若溢出槽恰好有通道缺采，则该槽按缺采返回 null、不触发错误。

### 10.4 跨端字节记账口径

`execution.copies[*]` 在原字段上新增 `data_bytes/mask_bytes/index_bytes`，
恒有 `bytes = data_bytes + mask_bytes + index_bytes`；
`execution.copy_bytes` 新增三项跨方向合计。口径：

| 复制情形 | 载荷 | 字节 |
| --- | --- | --- |
| 稀疏通道首次 H2D（规范在 CPU） | 收到的读数列（dtype，k 条）+ 相对槽位索引列（int64，k 条） | `k·itemsize + k·8` |
| 已对齐窗口张量跨端（节点产物/CPU 节点产物上加速端、故障 D2H 回取） | 定长值缓冲 + 有效性掩码（bool） | `L·itemsize + L·1` |
| 同一 `(张量, 目标设备)` 镜像 | 缓存复用，不重复复制、不重复记账 | 0 |

`gap` 无故障实测：3 笔稀疏 H2D = `72+72+96 = 240B`（值 80 + 索引 160，
掩码 0）。`gap_fault` 实测：前两笔稀疏 H2D `72+72`，故障回退把
`acc_relu` 对齐窗口 D2H `32+8=40B`（`due_to_fault=true`，
`fault.fallback_copy_seqs=[3]`），合计 **184B**（H2D 144 / D2H 40；
值 80 + 掩码 8 + 索引 96）。

### 10.5 部分写入回退与 CPU 一致性

窗口引擎与稠密引擎共用 `plan_placement`、`CpuBackend`、
`SimulatedAccelerator`（故障时只写前 `partial_elements` 个窗口元素即抛
`AcceleratorPartialWriteError`，`partial_write_bytes=written·itemsize`）与
同一回退规则：故障节点 + `descendants` 全部标记 CPU 回退；故障节点立即在
CPU 按掩码补算（输入按需跨端取回并标 `due_to_fault`）；故障前
`completed` 节点列入 `fault.preserved_nodes` 不重算。每次请求另跑独立的
全程 CPU 窗口参考（重新对齐、全新数组），`cpu_reference` 给出
`results`（含 null）、`exact_match`（空位掩码与有效数值逐位）、
`null_pattern_match`、`allclose`、`max_abs_diff`（仅有效槽）。
`gap_fault` 与无故障 `gap` 的 `results` 完全相等且三方（混合回退/无故障
混合/全 CPU）逐位一致。

### 10.6 端点与样例清单

| 方法/路径 | 说明 |
| --- | --- |
| `POST /api/v1/window-infer` | 主 API（OpenAPI 示例 `gap/gap_fault/nonfinite`） |
| `POST /api/v1/infer_window` | 同上的下划线别名 |
| `POST /api/v1/demo/window/{name}` | 无请求体运行 `gap`/`gap_fault`/`nonfinite`（nonfinite 返回 400 上报） |
| `GET /api/v1/window-samples`、`GET /api/v1/window-samples/{name}` | 列出/获取内置窗口样例 |
| `scripts/verify_window_http.py [BASE] [SAMPLES_DIR]` | 28 项真实 HTTP 断言 |
| `scripts/curl_gap_demo.sh [PORT]` | 用 Dockerfile 同款 CMD 起服务并 curl 实操，输出存档 |

