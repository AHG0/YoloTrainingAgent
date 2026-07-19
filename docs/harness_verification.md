# Agent Harness 验收记录

验收日期：2026-07-16

## 结论

当前 Harness 已达到“可用于训练 Agent 回归门禁”的水平，但还不能标记为完整的企业级 Harness 平台。核心安全闭环、证据闭环和真实 LLM 回放均已通过；批量 Suite、异步断点续跑、Shadow 流量和更完整的故障矩阵仍需继续建设。

## 本次真实证据

基线案例：`hcase_5d28b6da8986`

| 验收项 | 结果 | 证据 |
| --- | --- | --- |
| 真实候选 LLM 回放 | 通过 | `hexec_2d215fe35c7a`、`hexec_8e38facea80d`，均为 14/14 |
| 语义决策一致性 | 通过 | 两次决策指纹均为 `96325449...e2b12` |
| 完整轨迹一致性 | 允许波动 | LLM 原始提案和审计 Trace 不同，训练参数相同 |
| 无训练副作用 | 通过 | 回放前后 Run/Job/Experiment 均为 20/17/17 |
| Cassette 隔离 | 通过 | 四个发现工具均从 `harness_cassette` 执行 |
| 工具失败即停止 | 通过 | `hexec_725f14fd1c55` 注入数据质量工具失败，2/2 故障规则通过 |
| LangGraph 生命周期 | 通过 | execute、evaluate、persist 三节点均持久化 |
| MySQL 证据 | 通过 | replay 与 fault 执行均有 terminal status、hard gate 和完整 payload |
| 上下文脱敏 | 通过 | 无项目绝对路径，无未脱敏敏感键 |
| 陈旧运行回收 | 通过 | 超时 running 执行会转为 error 并追加 reconciliation 节点 |

当前模型使用 `qwen3:4b` 的 JSON Contract 协议。真实指标为工具成功率 100%、自主选择占比 20%、原生 Tool Calling 率 0%、协议恢复依赖 0%。这表示 LLM 自主生成最终完整训练配置，四个证据发现步骤由 Runtime 受控调度。

## 尚未达到的成熟能力

1. Harness Suite：按任务、风险和模型版本批量执行案例，并配置发布阈值。
2. 异步与恢复：回放任务进入持久队列，LangGraph 使用持久 Checkpointer 从节点断点继续；当前只能识别并关闭中断运行。
3. 故障矩阵：继续增加超时、畸形 JSON、重复 Tool Call、部分结果、数据库暂时不可用和 LLM 不可用。
4. Shadow 模式：新 Agent 对真实请求只做旁路决策，不触发训练，并与生产策略自动比较。
5. 模型对照：在同一 Cassette 上比较 `qwen3:4b JSON Contract` 与原生 Tool Calling 模型的成功率、延迟、恢复依赖和语义决策质量。

只有上述能力进入自动化 CI/发布门禁后，才应把项目标记为“完整成熟 Harness”。
