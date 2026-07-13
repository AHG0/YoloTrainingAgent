# YoloTrainingAgent

一个面向 YOLO 检测模型的受约束自主实验系统。大模型负责分析数据集、历史实验与运行资源，并通过 Tool Calling 生成训练方案；后端负责参数校验、预算控制、异步 GPU 训练、锁定 Holdout 评估、自动多轮实验、断点恢复和完整审计。

## 系统组成

| 服务 | 默认地址/队列 | 作用 | 是否必需 |
| --- | --- | --- | --- |
| Ollama | `http://127.0.0.1:11434` | 训练 Agent 的本地 LLM 推理 | 使用 LLM 自主决策时必需 |
| Redis | `127.0.0.1:6379` | Celery Broker 与结果存储 | 真实训练必需 |
| Celery worker | `trainer` 队列 | 在独立持久进程中执行 YOLO 训练与 Holdout 评估 | 真实训练必需 |
| FastAPI | `http://127.0.0.1:8000` | Agent、训练、实验、模型资产等 API | 必需 |
| React/Vite | `http://127.0.0.1:5173` | 总览、运行中心、实验历史与模型资产界面 | 必需 |

训练任务不能由 FastAPI 后台线程代替 Celery worker。API 重启时，本地线程会中断，而 Celery worker 能继续持有训练任务并更新进度。

## 推荐启动方式

Windows + NVIDIA GPU 环境推荐使用以下组合：

- Redis 使用 Docker Desktop；
- Ollama、FastAPI、Celery worker 和前端在 Windows 本机运行；
- FastAPI 与 Celery worker 共用项目根目录、`.env`、`.venv` 和 `data/`；
- YOLO 直接使用本机 CUDA，避免 Docker GPU、目录映射和 Ollama 网络配置问题。

后续所有 PowerShell 命令均以项目目录 `D:\Projects\GDSAgent` 为准。

## 一、首次安装

### 1. 环境要求

- Windows 10/11 与 PowerShell；
- Python 3.11；
- Node.js 20 或更高版本；
- Docker Desktop（用于 Redis）；
- Ollama；
- 真实 GPU 训练需要 NVIDIA 驱动和支持 CUDA 的 PyTorch。

当前开发环境已验证的组合为 Python 3.11、Node.js 24、Ultralytics 8.4、PyTorch CUDA 12.8 和 NVIDIA RTX 5060 Laptop GPU。其他兼容版本也可以使用。

### 2. 创建 Python 环境并安装后端依赖

```powershell
cd D:\Projects\GDSAgent

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

`ultralytics` 安装的 PyTorch 不一定支持 CUDA。请根据本机驱动安装对应的 CUDA wheel。下面是当前项目已验证的 CUDA 12.8 示例：

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

确认 Python、Ultralytics 和 GPU 状态：

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe -c "import torch, ultralytics; print('torch=', torch.__version__); print('ultralytics=', ultralytics.__version__); print('cuda=', torch.cuda.is_available()); print('cuda_version=', torch.version.cuda); print('gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

真实训练前必须看到 `cuda=True`。项目默认 `TRAINER_REQUIRE_GPU=true`，CUDA 不可用时会快速失败，不会悄悄退回 CPU。

### 3. 安装前端依赖

```powershell
cd D:\Projects\GDSAgent\frontend
npm ci
```

### 4. 创建环境变量文件

仓库不提交本机密钥和路径。首次启动时复制模板：

```powershell
cd D:\Projects\GDSAgent
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

本机完整训练建议至少包含以下配置：

```dotenv
APP_NAME=GDSAgent
APP_ENV=development
API_HOST=127.0.0.1
API_PORT=8000
FRONTEND_ORIGIN=http://localhost:5173

LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
LLM_MODEL=qwen3:8b
TRAINING_AGENT_LLM_MODEL=qwen3:4b
EMBEDDING_MODEL=bge-m3
VLM_MODEL_KEY=ollama_llava_phi3

REDIS_URL=redis://127.0.0.1:6379/0
CELERY_BROKER_URL=redis://127.0.0.1:6379/0
CELERY_RESULT_BACKEND=redis://127.0.0.1:6379/1
TRAINER_LOCAL_FALLBACK=false
TRAINER_REQUIRE_GPU=true
TRAINER_QUEUE_PROBE_TIMEOUT_SECONDS=0.5

VECTOR_STORE_PATH=./data/vector_store
KNOWLEDGE_BASE_PATH=./data/knowledge_base
RAG_TOP_K=3
```

`TRAINER_LOCAL_FALLBACK` 只影响 dry-run；真实 YOLO 训练无论该值是什么都必须使用 Redis 和 Celery worker。

如需使用项目外部数据集，请同时检查 `backend/app/core/config.py` 中的数据集路径，或通过对应环境变量覆盖它们。

### 5. 安装 Ollama 模型

训练 Agent 最小依赖：

```powershell
ollama pull qwen3:4b
```

如需启用告警分析、RAG 和视觉检查，再安装：

```powershell
ollama pull qwen3:8b
ollama pull bge-m3
ollama pull llava-phi3
```

也可以使用项目脚本安装视觉模型：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\pull_vlm.ps1
```

## 二、完整启动顺序

首次启动 Docker Desktop 后，分别打开终端运行以下步骤。除前端终端外，其余终端都应位于项目根目录。

### 终端 1：启动 Ollama

Windows 版 Ollama 通常会自动作为后台服务运行。先检查：

```powershell
Invoke-RestMethod http://127.0.0.1:11434/api/tags
```

如果无法连接，再启动服务并保持终端运行：

```powershell
ollama serve
```

不要重复启动两个 Ollama 实例。若提示 `11434` 端口已占用，通常说明服务已经启动。

### 终端 2：启动 Redis

```powershell
cd D:\Projects\GDSAgent
docker compose up -d redis
docker compose exec redis redis-cli ping
```

最后一条命令应返回 `PONG`。如果提示找不到 Docker Linux Engine，请先启动 Docker Desktop，并等待引擎完成初始化。

### 终端 3：启动 Celery GPU 训练 worker

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe -m celery `
  -A backend.app.tasks.celery_app.celery_app `
  worker `
  --loglevel=INFO `
  --queues=trainer `
  --pool=solo
```

Windows 必须保留 `--pool=solo`。worker 启动日志中应能看到以下任务：

- `gdsagent.train_yolo_task`
- `gdsagent.advance_training_campaign_task`

每次修改后端训练、Celery task、评估或 Agent 代码后，都要重启该 worker；FastAPI 的 `--reload` 不会重载 Celery worker。

### 终端 4：启动 FastAPI

推荐使用仓库脚本：

```powershell
cd D:\Projects\GDSAgent
powershell -ExecutionPolicy Bypass -File scripts\start-backend.ps1
```

等价命令：

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

需要停止旧 API 并加载最新代码时：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start-backend.ps1 -Restart
```

### 终端 5：启动前端

```powershell
cd D:\Projects\GDSAgent
powershell -ExecutionPolicy Bypass -File scripts\start-frontend.ps1
```

等价命令：

```powershell
cd D:\Projects\GDSAgent\frontend
npm run dev
```

打开 `http://127.0.0.1:5173`。Vite 会将 `/api`、`/uploads` 和 `/data` 代理到 `http://127.0.0.1:8000`。

## 三、启动后检查

### 1. API 健康状态

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
Invoke-RestMethod http://127.0.0.1:8000/api/ready
```

应分别返回 `status=ok` 和 `status=ready`。

### 2. Redis 与 Celery 队列

```powershell
cd D:\Projects\GDSAgent
docker compose exec redis redis-cli ping
.\.venv\Scripts\python.exe -m celery `
  -A backend.app.tasks.celery_app.celery_app `
  inspect active_queues
```

Celery 检查结果中必须出现 `trainer` 队列。如果 Redis 正常但没有 `trainer`，真实训练提交会报 `Persistent trainer queue is unavailable`。

### 3. Ollama 与训练模型

```powershell
Invoke-RestMethod http://127.0.0.1:11434/api/tags
ollama list
```

列表中应包含 `.env` 的 `TRAINING_AGENT_LLM_MODEL`，默认是 `qwen3:4b`。

### 4. 前端页面

访问 `http://127.0.0.1:5173`，确认：

- 总览可以加载系统和实验数据；
- 运行中心可以读取训练数据集、锁定 Holdout 和历史实验；
- 模型资产可以查看权重与评估记录；
- 浏览器开发者工具中没有 `/api` 的网络错误。

## 四、运行训练 Agent

### 仅生成计划，不启动训练

```powershell
$body = @{
  task = "water_leak"
  objective = "在锁定 Holdout 上提升 mAP50-95，同时控制训练成本"
  mode = "plan"
  dry_run = $false
  use_llm_planner = $true
  constraints = @{
    max_epochs = 60
    max_batch = 16
    device = "auto"
    seed = 0
  }
  experiment_budget = @{
    max_rounds = 3
    max_total_epochs = 150
    min_improvement = 0.005
    primary_metric = "map50_95"
  }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/api/training-agent/runs `
  -ContentType "application/json" `
  -Body $body
```

### 启动真实自主多轮训练

推荐从前端“运行中心”操作：

1. 选择检测任务与可训练 DatasetVersion；
2. 选择独立且 `is_holdout_locked=true` 的 Holdout DatasetVersion；
3. 设置单轮 Epoch 上限、Batch 上限、最大实验轮数和总 Epoch 预算；
4. 选择“执行”并启动 Training Agent；
5. Agent 将依次完成数据集检查、资源检查、历史基线分析、训练方案决策、任务提交、GPU 训练、锁定 Holdout 评估和下一轮决策；
6. 任一节点报错后，当前实验和自动多轮 Campaign 会停止，不会继续消耗训练预算。

`mode=execute` 时，单轮 Epoch 不能超过剩余总 Epoch 预算。训练数据集不能兼作 Holdout，Holdout 必须冻结，否则请求会被后端拒绝。

### 可选：最小真实 YOLO 链路测试

以下脚本会生成小型合成检测数据，并实际提交 2 Epoch YOLO 训练，会占用 GPU：

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe scripts\smoke_real_training.py
```

运行前必须确保 Redis 与 Celery worker 已启动。

## 五、训练进度、日志与产物

运行中心会按 Epoch 显示训练指标，不再周期性输出“等待 `results.csv`”占位日志。关键本地目录如下：

| 内容 | 路径 |
| --- | --- |
| Training Agent 运行记录 | `data/agent_shared/training_agent_runs/` |
| 实验与自动多轮 Campaign | `data/agent_shared/experiments/` |
| 训练任务状态 | `data/agent_shared/training_jobs/*.json` |
| 每个任务的训练日志 | `data/agent_shared/training_jobs/logs/` |
| Ultralytics 原始运行目录 | `data/agent_shared/training_jobs/runs/<job_id>/` |
| 统一模型权重 | `data/agent_shared/training_jobs/weights/` |
| 训练指标与中间产物 | `data/agent_shared/training_jobs/artifacts/` |
| 锁定 Holdout 导出 | `data/agent_shared/holdout_exports/` |
| 数据集 YOLO 导出 | `data/agent_shared/dataset_exports/` |

训练成功后，`best.pt` 会复制到统一权重目录；`last.pt` 用于失败或中断后的断点恢复。不要在任务运行中删除 `training_jobs/runs/<job_id>`。

## 六、中断与断点恢复

- 训练过程中不要关闭 Celery worker；关闭 FastAPI 或前端不会终止由 Celery 持有的训练；
- worker 或系统异常中断后，重新依次启动 Redis、worker、API 和前端；
- 如果对应任务存在 `runs/<job_id>/weights/last.pt`，可在运行中心使用“断点恢复”；
- 恢复后进度从 checkpoint 的 Epoch 继续，前端进度条会同步恢复；
- 没有 `last.pt` 的失败任务不能恢复，只能重新提交；
- 修改训练代码后应等待当前任务结束再重启 worker，避免人为制造中断。

## 七、停止与重启

前端、FastAPI、Celery worker 和手动启动的 Ollama 均可在对应终端按 `Ctrl+C` 停止。

停止 Redis：

```powershell
cd D:\Projects\GDSAgent
docker compose stop redis
```

停止并移除 Compose 容器但保留 Redis 数据卷：

```powershell
docker compose down
```

不要随意运行 `docker compose down -v`，该命令会删除 Redis 数据卷。

推荐重启顺序：Redis → Ollama → Celery worker → FastAPI → 前端。

## 八、常见启动故障

### `Persistent trainer queue is unavailable`

依次检查：

1. `docker compose exec redis redis-cli ping` 是否返回 `PONG`；
2. Celery worker 是否仍在运行；
3. worker 是否带有 `--queues=trainer --pool=solo`；
4. API 与 worker 是否使用相同的 `.env`；
5. 修改 Celery 代码后是否重启了 worker；
6. `inspect active_queues` 是否能看到 `trainer`。

### `Retry limit exceeded while trying to reconnect to the Celery result store`

Redis 曾中断或 worker 保留了失效连接。先确认 Redis 恢复，再完整重启 Celery worker；必要时再重启 API。不要只重启前端。

### CUDA 不可用或训练落到 CPU

使用本文第一部分的 Python 命令检查 `torch.cuda.is_available()`。如果为 `False`，重新安装与 NVIDIA 驱动匹配的 CUDA PyTorch wheel，并重启 worker。worker 启动在哪个 Python 环境，训练就使用哪个环境。

### `experiment budget exhausted` / `experiment epoch budget exceeded`

这是预算保护而不是队列错误。新建 Campaign，或调整运行中心中的 `max_rounds`、`max_total_epochs` 和单轮 `max_epochs`，并保证本轮计划不超过剩余 Epoch 预算。

### `is_holdout_locked=true`

执行模式必须使用独立的冻结 Holdout 数据集。不要把训练集本身标记为 Holdout；应创建/选择 `purpose=holdout` 且 `is_holdout_locked=true` 的 DatasetVersion。

### 修改代码后页面仍是旧行为

- 前端代码：重启 Vite，必要时执行 `npm run build`；
- API 代码：开发模式通常自动 reload，也可以执行 `scripts\start-backend.ps1 -Restart`；
- 训练、评估、Celery task 代码：必须手动重启 Celery worker。

## 九、测试与构建

后端测试：

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe -m pytest -q
```

前端生产构建：

```powershell
cd D:\Projects\GDSAgent\frontend
npm run build
```

## 十、Docker Compose 说明

`docker-compose.yml` 定义了 Redis、API、worker 和 Nginx 前端，但当前容器配置没有声明 NVIDIA GPU，也不能直接使用 Windows 主机的 `127.0.0.1:11434` Ollama 地址。因此不要用全容器模式执行真实训练。

本文已验证并推荐的 Compose 用法仅是启动 Redis：

```powershell
docker compose up -d redis
```

如果后续需要完整容器化部署，必须先补充 NVIDIA Container Toolkit/GPU 声明、Ollama 容器或 `host.docker.internal` 地址、项目配置与模型权重挂载，再执行全栈 Compose。当前真实训练请使用本文的“Redis 容器 + Windows 本机服务”方案。

## 主要文档

- [`docs/autonomous_training_agent.md`](docs/autonomous_training_agent.md)：受约束决策、实验预算、锁定 Holdout、自动多轮实验与恢复机制；
- [`docs/agent_architecture.md`](docs/agent_architecture.md)：后端 Agent 与共享基础设施架构；
- [`docs/TRAINING_AGENT_DECISION_SPACE.md`](docs/TRAINING_AGENT_DECISION_SPACE.md)：参数生成边界、服务端校验和量化评测口径；
- [`configs/training_decision_space.yaml`](configs/training_decision_space.yaml)：模型白名单、参数边界和训练成本约束。
