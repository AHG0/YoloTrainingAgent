# auto-label-project 强化审查

## 当前可复用能力

- `scripts/run_batch.ps1` 已经具备端到端批处理入口：原始图片/视频预处理、direct 标注、样本校验、Label Studio 导出。
- `configs/autolabel.yaml` 已把模型、路径、预处理、分类、几何检测、crop 复核和导出策略配置化，适合作为 GDSAgent 的外部工具。
- `autolabel/pipeline.py`、`autolabel/orchestrator.py` 已拆出可复用模块，不是单纯脚本堆叠。
- `tests/test_contract.py` 覆盖了合同校验、Label Studio 格式、tile 检测、crop 复核、JSON 解析失败清理等关键路径。

## 已接入 GDSAgent 的方式

- GDSAgent 通过 `backend.app.services.agents.external_autolabel_tool` 调用 `D:\Projects\auto-label-project\scripts\run_batch.ps1`。
- 默认 raw images 使用 `D:\Projects\datasets\leak_packages`。
- 默认不再传 `-DryRunModels`，除非请求显式设置 `dry_run_models=true`。
- 外部工具返回 `manifest_path`、`metadata_dir`、`labelstudio_json`，后续可以继续被数据集版本化、训练和错误分析 Agent 消费。

## 继续加强点

1. 工具运行结果契约化

   当前 `run_batch.ps1` 主要靠 stdout 和固定目录输出。建议新增 `run_summary.json`，字段包括 `batch_name`、输入路径、配置 hash、模型版本、样本数、成功数、失败数、失败原因分布、输出文件路径和耗时。GDSAgent 可以直接读取这个 JSON，而不是解析文本。

2. 增量恢复和幂等

   批量标注可能中途失败。建议按 sample 记录状态：`preprocessed`、`detected`、`cropped`、`classified`、`validated`、`exported`、`failed`。重跑同一批次时只补失败或缺失样本，避免重复调用 VLM。

3. 数据质量报告

   在导出 Label Studio 前增加 `quality_report.json`：空框率、小目标率、低置信度率、重复框率、crop 无效率、类别分布、图片尺寸分布。这个报告可以直接进入错误分析 Agent，形成“数据问题 -> 模型误差”的解释链。

4. Python SDK 入口

   目前 GDSAgent 先通过 PowerShell 脚本集成。建议在 `auto-label-project` 内提供 `autolabel.sdk.run_batch(config)`，脚本只做 CLI 包装。这样后端、测试和未来任务队列可以直接调用 Python API。

5. 配置校验

   建议用 Pydantic 定义 `autolabel.yaml` 的 schema，启动前校验路径、模型 key、阈值范围、导出路径和环境变量。这样配置错误会在任务开始前失败，而不是跑到模型调用阶段才失败。

6. 可观测性

   建议统一结构化日志，至少记录 `batch_id`、`sample_id`、`stage`、`model_name`、`model_version`、`latency_ms`、`retry_count`、`error_type`。这会让面试时的“工程化”表达更扎实，也方便后续接 Prometheus 或 OpenTelemetry。

7. 测试拆分

   当前大量能力集中在 `tests/test_contract.py`。建议按模块拆分：`test_preprocess.py`、`test_detector_adapter.py`、`test_pipeline_retry.py`、`test_export_labelstudio.py`、`test_cli_batch.py`，并补一条真实 CLI dry-run 集成测试。

8. 与训练版本管理打通

   `auto-label-project` 输出的 metadata 应补充 `source_dataset`、`label_policy_version`、`prompt_version`、`detector_model_version`、`classifier_model_version`。这些字段进入 GDSAgent 的 `DatasetVersion` 后，训练效果变化才能回溯到“哪批数据、哪版提示词、哪版标注模型”。
