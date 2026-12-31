export type PageKey =
  | "dashboard"
  | "chat"
  | "agent-run"
  | "experiments"
  | "benchmarks"
  | "trainer"
  | "eval-report";

export type NavigationGroup = {
  label: string;
  items: Array<{ key: PageKey; label: string }>;
};

export const NAVIGATION_GROUPS: NavigationGroup[] = [
  { label: "运营中心", items: [{ key: "dashboard", label: "系统总览" }, { key: "chat", label: "Agent 对话" }] },
  {
    label: "自主实验",
    items: [
      { key: "agent-run", label: "运行中心" },
      { key: "experiments", label: "实验记录" },
      { key: "benchmarks", label: "对照验证" },
    ],
  },
  {
    label: "训练与交付",
    items: [
      { key: "trainer", label: "训练任务" },
      { key: "eval-report", label: "评估与发布" },
    ],
  },
];

export const PAGE_KEYS = NAVIGATION_GROUPS.flatMap((group) => group.items.map((item) => item.key));

export const PAGE_PATHS: Record<PageKey, string> = {
  dashboard: "/dashboard",
  chat: "/chat",
  "agent-run": "/agent-run",
  experiments: "/experiments",
  benchmarks: "/benchmarks",
  trainer: "/trainer",
  "eval-report": "/eval-report",
};

export const PAGE_TITLES: Record<PageKey, { title: string; subtitle: string }> = {
  dashboard: { title: "系统总览", subtitle: "训练运营、服务健康、量化指标与风险状态" },
  chat: { title: "Agent 对话", subtitle: "用自然语言驱动受控训练 Agent，实时查看工具调用与决策" },
  "agent-run": { title: "自主训练", subtitle: "设置目标和成本上限，查看系统如何决策并完成训练" },
  experiments: { title: "实验记录", subtitle: "回看每次决策、训练结果、模型权重和执行记录" },
  benchmarks: { title: "对照验证", subtitle: "在相同条件下比较自主方案、固定方案和自动调优方案" },
  trainer: { title: "训练任务", subtitle: "管理训练进度、日志、断点恢复和模型产物" },
  "eval-report": { title: "评估与发布", subtitle: "比较候选模型，查看独立测试结果并决定是否发布" },
};
