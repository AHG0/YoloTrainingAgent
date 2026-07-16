# YoloTrainingAgent

一个面向 YOLO 检测模型的受约束自主实验系统。大模型负责分析数据集、历史实验与运行资源，并通过 Tool Calling 生成训练方案；后端负责参数校验、预算控制、异步 GPU 训练、锁定 Holdout 评估、自动多轮实验、断点恢复和完整审计。

## 系统组成


| 服务            | 默认地址/队列                  | 作用                             | 是否必需           |
| ------------- | ------------------------ | ------------------------------ | -------------- |
| Ollama        | `http://127.0.0.1:11434` | 训练 Agent 的本地 LLM 推理            | 使用 LLM 自主决策时必需 |
| MySQL         | `127.0.0.1:3307`         | Run、Experiment、Job、Tool Call 事实库 | 必需             |
| Redis         | `127.0.0.1:6379`         | Celery Broker 与结果存储            | 真实训练必需         |
| Celery 控制 worker | `agent.control` 队列 | 执行 LLM 规划、Tool Calling 与实验编排，不被长训练阻塞 | 自主训练必需 |
| Celery GPU worker | `trainer.gpu`、`evaluation.gpu` 队列 | 串行执行 YOLO 训练与独立发布评估 | 真实训练必需 |
| FastAPI       | `http://127.0.0.1:7000`  | Agent、训练、实验、模型资产等 API          | 必需             |
| React/Vite    | `http://127.0.0.1:5173`  | 系统总览、Agent 运行、实验记录、对照验证、训练任务与评估发布 | 必需             |


训练任务不能由 FastAPI 后台线程代替 Celery worker。API 重启时，本地线程会中断，而 Celery worker 能继续持有训练任务并更新进度。

## 推荐启动方式

Windows + NVIDIA GPU 环境推荐使用以下组合：

- MySQL 与 Redis 使用 Docker Desktop；
- Ollama、FastAPI、Celery worker 和前端在 Windows 本机运行；
- FastAPI 与 Celery worker 共用项目根目录、`.env`、`.venv` 和 `data/`；
- YOLO 直接使用本机 CUDA，避免 Docker GPU、目录映射和 Ollama 网络配置问题。

后续所有 PowerShell 命令均以项目目录 `D:\Projects\GDSAgent` 为准。

## 一、首次安装

### 1. 环境要求

- Windows 10/11 与 PowerShell；
- Python 3.11；
- Node.js 20 或更高版本；
- Docker Desktop（用于 MySQL 与 Redis）；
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
API_PORT=7000
FRONTEND_ORIGIN=http://localhost:5173

STORAGE_BACKEND=mysql
MYSQL_DATABASE=gdsagent
MYSQL_USER=gdsagent
MYSQL_PASSWORD=change_me
MYSQL_ROOT_PASSWORD=change_root_password
DATABASE_URL=mysql+pymysql://gdsagent:change_me@127.0.0.1:3307/gdsagent?charset=utf8mb4

LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
LLM_MODEL=qwen3:8b
TRAINING_AGENT_LLM_MODEL=qwen3:4b
EMBEDDING_MODEL=bge-m3
VLM_MODEL_KEY=ollama_llava_phi3

REDIS_URL=redis://127.0.0.1:6379/0
CELERY_BROKER_URL=redis://127.0.0.1:6379/0
CELERY_RESULT_BACKEND=redis://127.0.0.1:6379/1
AGENT_CONTROL_TASK_QUEUE=agent.control
TRAINER_TASK_QUEUE=trainer.gpu
EVALUATION_TASK_QUEUE=evaluation.gpu
TRAINER_REQUIRE_GPU=true
TRAINER_QUEUE_PROBE_TIMEOUT_SECONDS=0.5

# 正式环境必须开启，并从密钥管理系统注入三把不同的长密钥。
API_AUTH_ENABLED=false
API_VIEWER_KEY=
API_OPERATOR_KEY=
API_ADMIN_KEY=

VECTOR_STORE_PATH=./data/vector_store
KNOWLEDGE_BASE_PATH=./data/knowledge_base
RAG_TOP_K=3
```

训练任务始终通过 Redis 和 Celery worker 执行真实 YOLO 训练；系统不提供进程内回退或模拟训练模式。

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

### 终端 2：启动 MySQL 与 Redis

```powershell
cd D:\Projects\GDSAgent
docker compose up -d mysql redis
docker compose exec mysql mysqladmin ping -h 127.0.0.1 -u root -p
docker compose exec redis redis-cli ping
```

MySQL 应返回 `mysqld is alive`，Redis 应返回 `PONG`。如果提示找不到 Docker Linux Engine，请先启动 Docker Desktop，并等待引擎完成初始化。

从旧版 JSON 升级时，先预检再执行一次幂等导入：

```powershell
.\.venv\Scripts\python.exe scripts\import_json_stores_to_mysql.py --dry-run
.\.venv\Scripts\python.exe scripts\import_json_stores_to_mysql.py --allow-dangling-references
```

新安装不需要执行导入脚本。先运行数据库迁移，再启动 API 和训练进程：

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m alembic current
```

`alembic current` 应显示 `20260715_0001 (head)`。本地开发可以保留 `DATABASE_AUTO_CREATE_SCHEMA=true` 作为空库初始化保护；正式环境必须设为 `false`，并把 `alembic upgrade head` 放在发布流程中，禁止由应用进程自行改表。

### 终端 3：启动 Celery Agent 控制 worker

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe -m celery `
  -A backend.app.tasks.celery_app.celery_app `
  worker `
  --loglevel=INFO `
  --queues=agent.control `
  --pool=threads `
  --concurrency=4 `
  --hostname=gdsagent-control@%h
```

该 worker 只执行规划和实验编排，不要求 CUDA。即使 GPU 正在进行数小时训练，新的 Agent 规划和状态推进也不会被阻塞。

### 终端 4：启动 Celery GPU worker

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe -m celery `
  -A backend.app.tasks.celery_app.celery_app `
  worker `
  --loglevel=INFO `
  --queues=trainer.gpu,evaluation.gpu `
  --pool=solo `
  --concurrency=1 `
  --hostname=gdsagent-gpu@%h
```

Windows GPU worker 必须保留 `--pool=solo --concurrency=1`，防止同一张显卡并行启动两次训练。任务分工如下：

- `gdsagent.train_yolo_task`
- 控制队列：`gdsagent.run_training_agent_task`、`gdsagent.advance_training_campaign_task`
- GPU 队列：`gdsagent.train_yolo_task`、`gdsagent.evaluate_benchmark_release_task`

每次修改后端训练、Celery task、评估或 Agent 代码后，都要重启两个 worker；FastAPI 的 `--reload` 不会重载 Celery worker。

运行中心的 SSE 只负责订阅：Run 会在提交时先写入 MySQL，规划与 Tool Calling 由 `gdsagent.run_training_agent_task` 在控制 worker 中执行，流式事件写入带 24 小时 TTL 的 Redis 事件日志。浏览器会记录 Run ID 与事件游标，断线后从未读位置继续；关闭浏览器或重启 API 不会终止后台任务。

### 终端 5：启动 FastAPI

推荐使用仓库脚本：

```powershell
cd D:\Projects\GDSAgent
powershell -ExecutionPolicy Bypass -File scripts\start-backend.ps1
```

在默认本机配置下，该脚本会读取根目录 `.env`，自动确保 Docker Desktop、MySQL 和 Redis 可用，并在开发环境执行数据库迁移后再启动 API。若依赖由外部平台管理，可追加 `-SkipDependencies`。脚本默认读取 `API_PORT`；当前使用 7000，以避开部分 Windows Docker/Hyper-V 环境自动保留的 8000 端口段。

等价命令：

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 7000
```

需要停止旧 API 并加载最新代码时：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start-backend.ps1 -Restart
```

### 终端 6：启动前端

```powershell
cd D:\Projects\GDSAgent
powershell -ExecutionPolicy Bypass -File scripts\start-frontend.ps1
```

等价命令：

```powershell
cd D:\Projects\GDSAgent\frontend
npm run dev
```

打开 `http://127.0.0.1:5173`。Vite 会读取根目录 `.env` 的 `API_HOST`/`API_PORT`，并将 `/api`、`/uploads` 和 `/data` 代理到后端（默认 `http://127.0.0.1:7000`）。

## 三、启动后检查

### 1. API 健康状态

```powershell
Invoke-RestMethod http://127.0.0.1:7000/api/health
Invoke-RestMethod http://127.0.0.1:7000/api/ready
Invoke-RestMethod http://127.0.0.1:7000/api/system/status
```

前两个接口应分别返回 `status=ok` 和 `status=ready`。`/api/system/status` 会进一步检测 FastAPI、Redis、Celery `trainer` 队列、Ollama 规划模型、CUDA/Ultralytics 运行时以及数据配置，并给出 `planning_ready`、`training_ready` 和 `autonomous_training_ready` 三项结论；依赖离线时仍返回 HTTP 200，便于总览展示具体故障原因。

`GET /metrics` 暴露 Prometheus 文本格式的 HTTP 请求量、状态码、路由延迟直方图、活动请求数，以及 Agent Run、Training Job、Experiment 的持久状态计数。每个 API 响应还会回传 `X-Request-ID`，可用它关联 JSON 访问日志与故障请求。

总览支持直接启动或停止 Redis、Celery Worker 和 Ollama。服务控制接口只接受本机请求，并使用固定服务白名单，不接受任意系统命令。存在排队或运行中的训练任务时，后端会拒绝停止 Redis/Celery；停止 Redis 前还必须先停止 Celery Worker。FastAPI、GPU 运行时和数据配置由系统管理，不提供自停止按钮，避免后端失联或误操作驱动与文件。

### 2. Redis 与 Celery 队列

```powershell
cd D:\Projects\GDSAgent
docker compose exec redis redis-cli ping
.\.venv\Scripts\python.exe -m celery `
  -A backend.app.tasks.celery_app.celery_app `
  inspect active_queues
```

Celery 检查结果中必须同时出现 `agent.control`、`trainer.gpu` 和 `evaluation.gpu`。缺少控制队列时 Agent 无法规划；缺少 GPU 队列时真实训练或发布评估会保持不可用。

### 3. Ollama 与训练模型

```powershell
Invoke-RestMethod http://127.0.0.1:11434/api/tags
ollama list
```

列表中应包含 `.env` 的 `TRAINING_AGENT_LLM_MODEL`，默认是 `qwen3:4b`。

### 4. 前端页面

访问 `http://127.0.0.1:5173`，确认：

- 总览可以加载系统和实验数据；
- 运行中心可以读取训练数据集和隔离 Holdout，并实时展示本次决策；
- 实验记录只负责历史回放，对照验证只负责 Benchmark 与发布盲测；
- 训练任务可以查看任务、日志、断点和产物，评估与发布可以查看模型版本与门禁证据；
- 浏览器开发者工具中没有 `/api` 的网络错误。

## 四、运行训练 Agent

### 仅生成计划，不启动训练

```powershell
$body = @{
  task = "water_leak"
  objective = "在开发验证集上提升 mAP50-95，最终通过盲测发布 Holdout"
  mode = "plan"
  use_llm_planner = $true
  evaluation_protocol = "separated_v2"
  dataset_id = "ds_training_v1"
  development_dataset_id = "ds_development_v1"
  release_holdout_dataset_id = "ds_release_blind_v1"
  constraints = @{
    max_epochs = 60
    max_batch = 16
    device = "auto"
    seed = 0
  }
  experiment_budget = @{
    max_rounds = 3
    max_total_epochs = 150
    max_gpu_hours = 24
    max_failed_rounds = 2
    no_improvement_patience = 2
    prune_regression_margin = 0.15
    min_improvement = 0.005
    primary_metric = "map50_95"
    search_strategy = "hybrid"
  }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:7000/api/training-agent/runs `
  -ContentType "application/json" `
  -Body $body
```

### 启动真实自主多轮训练

推荐从前端“运行中心”操作：

1. 选择检测任务与可训练 DatasetVersion；
2. 选择 `evaluation_role=development` 的锁定开发验证集；
3. 选择独立的 `evaluation_role=release`、`blind=true` 发布 Holdout；
4. 设置单轮 Epoch、Batch、总 Epoch、GPU 小时、失败轮次和无提升耐心预算；
5. 选择“执行”并启动 Training Agent；
6. Agent 在开发验证集上进行 LLM/Optuna 混合多轮优化，发布 Holdout 不进入规划上下文；
7. 达到预算、连续无提升或失败阈值后停止，最佳候选再进入独立发布门禁。

执行前后端会比较训练集、开发验证集与发布 Holdout 的样本 ID、绝对路径和 SHA-256 内容哈希。任何重叠或无法完成的外部数据检查都会阻止真实训练，避免发布指标泄漏。

### 公平 Benchmark

“对照验证”页面使用相同数据、配对随机种子、Epoch/Batch 和 GPU 小时预算，依次执行 `agent`、`fixed`、`optuna_tpe` 三个策略。Benchmark 创建时会冻结历史实验截止时间，因此 Agent 不能读取同一 Benchmark 中其他策略刚产生的结果。API：

- `POST /api/training-agent/benchmarks`：创建实验设计；
- `POST /api/training-agent/benchmarks/{id}/advance`：幂等推进下一个 Trial；
- `GET /api/training-agent/benchmarks`：读取均值、95% 置信区间、配对胜负、校正后效果大小、精确符号检验、成功率、GPU 小时和单位成本效果；
- `POST /api/training-agent/benchmarks/{id}/release-evaluate`：统计证据达标后，将冻结候选提交到 Celery 执行一次隔离发布 Holdout 盲测；
- `POST /api/training-agent/runs/{run_id}/retry-evaluation`：训练成功但开发评估失败时复用已有权重重试，不重复消耗训练预算。

每个 Benchmark 同时最多提交一个真实训练 Trial，Celery 完成当前 Trial 后会自动推进下一项，不会并发争抢同一块 GPU。
默认需要至少 5 个配对随机种子，且每个对照策略都达到该样本数后才形成发布级证据。系统同时报告小样本校正效果大小、精确符号检验和多重比较校正；样本不足或结论不稳健时只显示“证据不足”，不会把一次偶然提升包装成 Agent 优势。盲测只读取冻结候选和 `blind=true` 的发布 Holdout，不会把发布指标回流给调参；泛化差距或 Recall 未达到预设门槛时会明确拒绝发布。
误差分析预测采用有界小批次流式推理，避免大型验证集在 8 GiB GPU 上被一次性装入显存。历史失败原因保留在 Run 审计中，恢复成功后的 Trial 当前状态不会继续携带旧错误。

Agent 历史证据按评估协议和开发集严格隔离，并按多种子均值、波动惩罚与 GPU 小时聚合相同配置。LLM 仍负责生成完整方案，`rank_training_candidate` 负责可审计的同预算证据重排；显式后续实验保留探索自由。小预算 Optuna 使用 `n_startup_trials=1`，第一条之后才会真正进入 TPE 密度建模，避免默认 10 条启动试验导致三条 Benchmark 实际退化为纯随机采样。

### 可选：最小真实 YOLO 链路测试

以下脚本会生成小型合成检测数据，并实际提交 2 Epoch YOLO 训练，会占用 GPU：

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe scripts\smoke_real_training.py
```

运行前必须确保 Redis 与 Celery worker 已启动。

## 五、训练进度、日志与产物

运行中心会按 Epoch 显示训练指标，不再周期性输出“等待 `results.csv`”占位日志。关键本地目录如下：


| 内容                  | 路径                                               |
| ------------------- | ------------------------------------------------ |
| Agent、实验、任务与 Tool Call 状态 | MySQL `gdsagent` 数据库                    |
| 迁移前 JSON 备份          | `data/agent_shared/`                             |
| 每个任务的训练日志           | `data/agent_shared/training_jobs/logs/`          |
| Ultralytics 原始运行目录  | `data/agent_shared/training_jobs/runs/<job_id>/` |
| 统一模型权重              | `data/agent_shared/training_jobs/weights/`       |
| 训练指标与中间产物           | `data/agent_shared/training_jobs/artifacts/`     |
| 锁定 Holdout 导出       | `data/agent_shared/holdout_exports/`             |
| 数据集 YOLO 导出         | `data/agent_shared/dataset_exports/`             |


训练成功后，`best.pt` 会复制到统一权重目录；`last.pt` 用于失败或中断后的断点恢复。不要在任务运行中删除 `training_jobs/runs/<job_id>`。

## 六、中断与断点恢复

- 训练过程中不要关闭 Celery worker；关闭 FastAPI 或前端不会终止由 Celery 持有的训练；
- worker 或系统异常中断后，重新依次启动 MySQL、Redis、worker、API 和前端；
- 如果对应任务存在 `runs/<job_id>/weights/last.pt`，可在运行中心使用“断点恢复”；
- 恢复后进度从 checkpoint 的 Epoch 继续，前端进度条会同步恢复；
- 没有 `last.pt` 的失败任务不能恢复，只能重新提交；
- 修改训练代码后应等待当前任务结束再重启 worker，避免人为制造中断。

## 七、停止与重启

前端、FastAPI、Celery worker 和手动启动的 Ollama 均可在对应终端按 `Ctrl+C` 停止。

停止 MySQL 与 Redis：

```powershell
cd D:\Projects\GDSAgent
docker compose stop mysql redis
```

停止并移除 Compose 容器但保留 MySQL 与 Redis 数据卷：

```powershell
docker compose down
```

不要随意运行 `docker compose down -v`，该命令会删除 MySQL 与 Redis 数据卷。

推荐重启顺序：MySQL → Redis → Ollama → Celery worker → FastAPI → 前端。

## 八、常见启动故障

### `Persistent trainer queue is unavailable`

依次检查：

1. `docker compose exec redis redis-cli ping` 是否返回 `PONG`；
2. 控制 Worker 与 GPU Worker 是否都仍在运行；
3. 控制 Worker 是否带有 `--queues=agent.control`，GPU Worker 是否带有 `--queues=trainer.gpu,evaluation.gpu --pool=solo`；
4. API 与 worker 是否使用相同的 `.env`；
5. 修改 Celery 代码后是否重启了 worker；
6. `inspect active_queues` 是否能同时看到 `agent.control`、`trainer.gpu` 和 `evaluation.gpu`。

### `Retry limit exceeded while trying to reconnect to the Celery result store`

Redis 曾中断或 worker 保留了失效连接。先确认 Redis 恢复，再完整重启 Celery worker；必要时再重启 API。不要只重启前端。

### CUDA 不可用或训练落到 CPU

使用本文第一部分的 Python 命令检查 `torch.cuda.is_available()`。如果为 `False`，重新安装与 NVIDIA 驱动匹配的 CUDA PyTorch wheel，并重启 worker。worker 启动在哪个 Python 环境，训练就使用哪个环境。

### `experiment budget exhausted` / `experiment epoch budget exceeded`

这是预算保护而不是队列错误。Campaign 同时受 `max_rounds`、`max_total_epochs`、`max_gpu_hours`、`max_failed_rounds` 和 `no_improvement_patience` 控制，状态可通过 `/api/training-agent/campaigns` 查询。同一 Campaign 同时只允许一个活动实验；进入 stopped/completed/failed 后不能用原 ID 绕过预算重新提交。

### `is_holdout_locked=true`

新协议需要两份隔离评估视图：开发验证可以使用版本化训练数据的内置 val，也可以使用 `purpose=holdout`、`evaluation_role=development`、`is_holdout_locked=true` 的独立版本；发布集必须使用 `evaluation_role=release`、`blind=true`。发布集的路径、样本 ID 和内部说明在注册响应及普通查询 API 中都会被脱敏。

### 修改代码后页面仍是旧行为

- 前端代码：重启 Vite，必要时执行 `npm run build`；
- API 代码：开发模式通常自动 reload，也可以执行 `scripts\start-backend.ps1 -Restart`；
- 训练、评估、Celery task 代码：必须手动重启 Celery worker。

## 九、测试与构建

安装开发质量工具并运行后端静态检查、覆盖率门禁：

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
.\.venv\Scripts\python.exe -m ruff check backend
.\.venv\Scripts\python.exe -m coverage run -m pytest -q
.\.venv\Scripts\python.exe -m coverage report
```

校验数据库版本迁移（生产环境先备份数据库）：

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m alembic check
```

生产环境设置 `DATABASE_AUTO_CREATE_SCHEMA=false`，由发布流水线先执行迁移，再启动 API 和 worker；开发环境可保留自动初始化空库。

从旧版“自动建表”升级的现有数据库，应先核对表结构与当前模型一致，再执行一次 `python -m alembic stamp head` 建立版本基线；不要对缺表或字段不一致的数据库直接 stamp。本仓库当前开发 MySQL 已完成结构核对并标记到 `20260715_0001`。

前端生产构建、资源预算和浏览器冒烟测试：

```powershell
cd D:\Projects\GDSAgent\frontend
npm run build
npm run check:bundle
npm run test:e2e
```

同样的检查已写入 `.github/workflows/ci.yml`，每次推送和 Pull Request 都会阻止静态检查、迁移、覆盖率、构建预算或浏览器回归失败的变更进入主分支。

## 十、Docker Compose 说明

`docker-compose.yml` 定义了 MySQL、Redis、API、worker 和 Nginx 前端，但当前容器配置没有声明 NVIDIA GPU，也不能直接使用 Windows 主机的 `127.0.0.1:11434` Ollama 地址。因此不要用全容器模式执行真实训练。

本文已验证并推荐的 Compose 用法是启动 MySQL 与 Redis：

```powershell
docker compose up -d mysql redis
```

如果后续需要完整容器化部署，必须先补充 NVIDIA Container Toolkit/GPU 声明、Ollama 容器或 `host.docker.internal` 地址、项目配置与模型权重挂载，再执行全栈 Compose。当前真实训练请使用本文的“MySQL/Redis 容器 + Windows 本机服务”方案。

## 主要文档

- [docs/autonomous_training_agent.md](docs/autonomous_training_agent.md)：受约束决策、实验预算、锁定 Holdout、自动多轮实验与恢复机制；
- [docs/agent_architecture.md](docs/agent_architecture.md)：后端 Agent 与共享基础设施架构；
- [configs/training_decision_space.yaml](configs/training_decision_space.yaml)：模型白名单、参数边界和训练成本约束。
