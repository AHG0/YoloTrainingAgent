export type PageKey = "dashboard" | "training-agent" | "trainer" | "eval-report";
export const PAGE_TITLES: Record<PageKey, { title: string; subtitle: string }> = {
  dashboard: { title: "训练运营总览", subtitle: "自主训练、系统资源、指标与风险状态" },
  "training-agent": { title: "训练 Agent", subtitle: "受约束地决策数据集、模型和参数并执行 YOLO 训练" },
  trainer: { title: "模型与权重", subtitle: "追踪训练任务、权重产物和模型版本" },
  "eval-report": { title: "评估与发布", subtitle: "锁定 holdout 对比、错误分析和发布门禁" },
};
