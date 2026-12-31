import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import {
  AlertCircle,
  ArrowUp,
  ChevronDown,
  CircleDot,
  Cpu,
  Database,
  Layers,
  Loader2,
  Plus,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  Terminal,
  Trash2,
  X,
} from "lucide-react";

import { datasetApi, trainingAgentApi } from "../api";
import type { PageKey } from "../navigation";
import {
  TASK_OPTIONS,
  buildChatRequest,
  defaultChatConfig,
  newCampaignId,
  newThreadId,
  parseChatPrompt,
  type ChatConfig,
} from "../lib/chatPrompt";
import { formatJson } from "../lib/formatters";
import type { DatasetVersion } from "../types";
import type { TrainingAgentRun, TrainingAgentThread } from "../types/trainingAgent";

type Activity =
  | { kind: "stage"; label: string }
  | { kind: "tool"; name: string; outcome: string; detail: string }
  | { kind: "reasoning"; node: string; summary: string }
  | { kind: "text"; text: string };

type LiveTurn = {
  objective: string;
  config: ChatConfig;
  activities: Activity[];
  status: string;
  plan?: TrainingAgentRun["plan"];
  error?: string;
};

const CHAT_THREAD_STORAGE_KEY = "gdsagent.chat.thread";

const STATUS_LABEL: Record<TrainingAgentRun["status"], string> = {
  planning: "规划中",
  planned: "已出方案",
  awaiting_approval: "等待审批",
  executing: "执行中",
  rejected: "审批未通过",
  submitted: "已提交训练",
  completed: "已完成",
  failed: "失败",
};

/** Offline/test fallback: derive thread shells from runs when the thread API is unavailable. */
function fallbackThreads(runs: TrainingAgentRun[]): TrainingAgentThread[] {
  const byId = new Map<string, TrainingAgentRun[]>();
  for (const run of [...runs].sort((a, b) => a.created_at.localeCompare(b.created_at))) {
    const key = run.request?.thread_id || run.request?.campaign_id || run.run_id;
    byId.set(key, [...(byId.get(key) ?? []), run]);
  }
  return [...byId.entries()]
    .map(([threadId, group]) => {
      const latest = group[group.length - 1];
      return {
        thread_id: threadId,
        title: group[0]?.request?.objective || threadId,
        task: group[0]?.request?.task ?? "",
        created_at: group[0]?.created_at ?? "",
        updated_at: latest?.updated_at ?? "",
        last_run_id: latest?.run_id ?? null,
        last_status: latest?.status ?? null,
        run_ids: group.map((run) => run.run_id),
        run_count: group.length,
        message_count: group.length * 2,
        summary: "",
        summarized_message_count: 0,
      } satisfies TrainingAgentThread;
    })
    .sort((a, b) => b.updated_at.localeCompare(a.updated_at));
}

function formatTime(iso: string): string {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso.slice(5, 16).replace("T", " ");
  return date.toLocaleString("zh-CN", {
    month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
  });
}

function statusTone(status: string): string {
  if (status === "failed" || status === "rejected") return "bad";
  if (status === "awaiting_approval") return "warn";
  if (status === "completed" || status === "planned") return "ok";
  return "running";
}

function contextFromRun(run: TrainingAgentRun, fallback: ChatConfig): ChatConfig {
  const request = run.request;
  return {
    ...fallback,
    task: TASK_OPTIONS.includes(request?.task as ChatConfig["task"])
      ? (request.task as ChatConfig["task"])
      : fallback.task,
    datasetId: request?.dataset_id ?? fallback.datasetId,
    developmentDatasetId: request?.development_dataset_id ?? fallback.developmentDatasetId,
    releaseHoldoutDatasetId: request?.release_holdout_dataset_id ?? fallback.releaseHoldoutDatasetId,
    mode: request?.mode === "execute" ? "execute" : "plan",
    maxEpochs: request?.constraints?.max_epochs ?? fallback.maxEpochs,
    maxBatch: request?.constraints?.max_batch ?? fallback.maxBatch,
    useLlmPlanner: request?.use_llm_planner ?? fallback.useLlmPlanner,
    evaluationProtocol: request?.evaluation_protocol === "separated_v2" ? "separated_v2" : "auto",
  };
}

/** Runs that continue an earlier user turn (campaign rounds 2+). */
function continuedRunIds(runs: TrainingAgentRun[]): Set<string> {
  const ids = new Set<string>();
  for (const run of runs) {
    if (run.request?.continued_from_run_id) ids.add(run.run_id);
    for (const call of run.tool_calls ?? []) {
      if (call.tool !== "launch_next_experiment_round" || call.outcome !== "succeeded") continue;
      const launched = (call.result as { run_id?: unknown } | null | undefined)?.run_id;
      if (typeof launched === "string" && launched) ids.add(launched);
    }
  }
  return ids;
}

function datasetLabel(datasets: DatasetVersion[], id?: string): string {
  if (!id) return "自动选择";
  const found = datasets.find((item) => item.dataset_id === id);
  return found ? `${found.dataset_id} · ${found.sample_count} 样本` : id;
}

function ToolActivity({ name, outcome, detail }: { name: string; outcome: string; detail: string }) {
  return (
    <details className="codex-activity codex-activity--tool">
      <summary>
        <Terminal size={13} aria-hidden="true" />
        <span className="codex-activity__name">{name}</span>
        <span className={`codex-outcome codex-outcome--${outcome === "failed" ? "bad" : outcome === "skipped" ? "muted" : "ok"}`}>
          {outcome === "failed" ? "失败" : outcome === "skipped" ? "跳过" : "完成"}
        </span>
        <ChevronDown size={13} className="codex-activity__chevron" aria-hidden="true" />
      </summary>
      {detail && <pre className="codex-pre">{detail}</pre>}
    </details>
  );
}

function PlanCard({ plan }: { plan: NonNullable<TrainingAgentRun["plan"]> }) {
  const hyperparameters = Object.entries(plan.hyper_params ?? {});
  return (
    <div className="codex-plan">
      <div className="codex-plan__head">
        <Layers size={14} aria-hidden="true" />
        <strong>已校验训练方案</strong>
        <span className="codex-chip">{plan.planner}</span>
      </div>
      {plan.planner_rationale && <p className="codex-plan__rationale">{plan.planner_rationale}</p>}
      <div className="codex-plan__grid">
        <div><span>数据集</span><code>{plan.dataset?.dataset_id ?? "—"}</code></div>
        {hyperparameters.map(([key, value]) => (
          <div key={key}><span>{key}</span><code>{String(value)}</code></div>
        ))}
      </div>
    </div>
  );
}

function AnalysisCard({ analysis }: { analysis: NonNullable<TrainingAgentRun["analysis"]> }) {
  const metrics = Object.entries(analysis.normalized_metrics ?? {});
  return (
    <div className="codex-plan codex-plan--analysis">
      <div className="codex-plan__head">
        <Cpu size={14} aria-hidden="true" />
        <strong>复盘结果</strong>
        <span className={`codex-outcome codex-outcome--${analysis.ready_for_review ? "ok" : "muted"}`}>
          {analysis.ready_for_review ? "可进入复核" : "未达发布条件"}
        </span>
      </div>
      {analysis.headline && <p className="codex-plan__rationale">{analysis.headline}</p>}
      {metrics.length > 0 && (
        <div className="codex-plan__grid">
          {metrics.map(([key, value]) => (
            <div key={key}><span>{key}</span><code>{Number(value).toFixed(6)}</code></div>
          ))}
        </div>
      )}
      {analysis.next_actions?.length > 0 && (
        <ul className="codex-list">
          {analysis.next_actions.map((action, index) => <li key={index}>{action}</li>)}
        </ul>
      )}
    </div>
  );
}

function ApprovalGate({
  run,
  deciding,
  error,
  onDecide,
}: {
  run: TrainingAgentRun;
  deciding: boolean;
  error?: string;
  onDecide: (decision: "approve" | "reject") => void;
}) {
  const awaiting = run.status === "awaiting_approval";
  const approval = run.approval;
  return (
    <div className="codex-approval" role="group" aria-label="训练执行审批">
      <div className="codex-approval__head">
        <ShieldCheck size={14} aria-hidden="true" />
        <strong>{awaiting ? "等待人工审批 · plan → execute" : "plan 阶段已完成"}</strong>
        {approval && <span className="codex-chip">审批阶段 {approval.stage}</span>}
      </div>
      <p>
        {awaiting
          ? "训练方案已冻结并通过决策空间校验。只有批准后才会进入 execute 阶段：创建实验、导出数据集并提交 GPU 训练。"
          : "当前只完成了只读规划。批准后会基于这份已冻结的方案进入 execute 阶段并提交训练。"}
      </p>
      <div className="codex-approval__actions">
        <button
          type="button"
          className="codex-approval__approve"
          disabled={deciding}
          onClick={() => onDecide("approve")}
        >
          {deciding ? "处理中…" : awaiting ? "批准进入 execute" : "基于该方案执行训练"}
        </button>
        <button
          type="button"
          className="codex-approval__reject"
          disabled={deciding}
          onClick={() => onDecide("reject")}
        >
          拒绝
        </button>
      </div>
      {error && <div className="codex-error"><AlertCircle size={14} aria-hidden="true" /><span>{error}</span></div>}
    </div>
  );
}

function RunTurn({ run, datasets, continued, onOpenRun, onDecide, deciding, decisionError }: {
  run: TrainingAgentRun;
  datasets: DatasetVersion[];
  continued: boolean;
  onOpenRun: () => void;
  onDecide: (decision: "approve" | "reject") => void;
  deciding: boolean;
  decisionError?: string;
}) {
  const config = contextFromRun(run, defaultChatConfig(datasets, null));
  const request = run.request;
  return (
    <>
      {continued ? (
        <div className="codex-continuation" role="note">
          <span className="codex-chip">自动续跑</span>
          <span>沿用上一轮目标，Campaign 自动继续下一轮</span>
        </div>
      ) : (
        <article className="codex-msg codex-msg--user">
          <div className="codex-msg__meta"><span>你</span><time>{formatTime(run.created_at)}</time></div>
          <p>{request?.objective || run.run_id}</p>
          <div className="codex-chips">
            <span className="codex-chip">{request?.mode === "execute" ? "执行" : "规划"}</span>
            <span className="codex-chip">{config.task}</span>
            <span className="codex-chip">{datasetLabel(datasets, config.datasetId)}</span>
            <span className="codex-chip">≤{config.maxEpochs} 轮 · batch ≤{config.maxBatch}</span>
          </div>
        </article>
      )}
      <article className="codex-msg codex-msg--assistant">
        <div className="codex-msg__meta">
          <span className="codex-agent-mark"><Sparkles size={13} aria-hidden="true" /> GDSAgent</span>
          <span className={`codex-status codex-status--${statusTone(run.status)}`}>
            {STATUS_LABEL[run.status] ?? run.status}
          </span>
          <time>{formatTime(run.updated_at)}</time>
          <button type="button" className="codex-link" onClick={onOpenRun}>运行详情 ↗</button>
        </div>
        {run.tool_calls.length > 0 && (
          <div className="codex-activities">
            {run.tool_calls.map((call, index) => (
              <ToolActivity
                key={`${call.call_id ?? call.tool}-${index}`}
                name={call.tool}
                outcome={call.outcome}
                detail={formatJson(call.result ?? (call.summary || null))}
              />
            ))}
          </div>
        )}
        {run.plan && <PlanCard plan={run.plan} />}
        {(run.status === "awaiting_approval" || run.status === "planned") && (
          <ApprovalGate
            run={run}
            deciding={deciding}
            error={decisionError}
            onDecide={onDecide}
          />
        )}
        {run.approval?.status === "rejected" && (
          <div className="codex-approval codex-approval--rejected">
            <strong>审批未通过 · 未进入 execute 阶段</strong>
            <span>
              {run.approval.decided_by ? `审批人：${run.approval.decided_by}` : "审批已拒绝"}
              {run.approval.note ? ` · ${run.approval.note}` : ""}
            </span>
          </div>
        )}
        {run.analysis && <AnalysisCard analysis={run.analysis} />}
        {run.error && (
          <div className="codex-error"><AlertCircle size={14} aria-hidden="true" /><span>{run.error}</span></div>
        )}
        {!run.tool_calls.length && !run.plan && !run.analysis && !run.error && (
          <p className="codex-empty-note">该运行尚未产生可展示的执行记录。</p>
        )}
      </article>
    </>
  );
}

function LiveTurnView({ turn, datasets }: { turn: LiveTurn; datasets: DatasetVersion[] }) {
  const tokens = turn.activities.filter((item): item is Extract<Activity, { kind: "text" }> => item.kind === "text");
  return (
    <>
      <article className="codex-msg codex-msg--user">
        <div className="codex-msg__meta"><span>你</span><time>刚刚</time></div>
        <p>{turn.objective}</p>
        <div className="codex-chips">
          <span className="codex-chip">{turn.config.mode === "execute" ? "执行" : "规划"}</span>
          <span className="codex-chip">{turn.config.task}</span>
          <span className="codex-chip">{datasetLabel(datasets, turn.config.datasetId)}</span>
        </div>
      </article>
      <article className="codex-msg codex-msg--assistant" aria-live="polite">
        <div className="codex-msg__meta">
          <span className="codex-agent-mark"><Loader2 size={13} className="codex-spin" aria-hidden="true" /> GDSAgent</span>
          <span className="codex-status codex-status--running">{turn.status || "连接中"}</span>
        </div>
        {tokens.length > 0 && <pre className="codex-pre codex-pre--stream">{tokens.map((item) => item.text).join("")}</pre>}
        <div className="codex-activities">
          {turn.activities.filter((item) => item.kind !== "text").map((item, index) => {
            if (item.kind === "stage") {
              return <div className="codex-activity codex-activity--stage" key={index}><CircleDot size={13} aria-hidden="true" /><span>{item.label}</span></div>;
            }
            if (item.kind === "reasoning") {
              return <div className="codex-activity codex-activity--reason" key={index}><span className="codex-activity__name">{item.node}</span><span>{item.summary}</span></div>;
            }
            return <ToolActivity key={index} name={item.name} outcome={item.outcome} detail={item.detail} />;
          })}
        </div>
        {turn.plan && <PlanCard plan={turn.plan} />}
        {turn.error && <div className="codex-error"><AlertCircle size={14} aria-hidden="true" /><span>{turn.error}</span></div>}
      </article>
    </>
  );
}

export function ChatPage({ onNavigate }: { onNavigate: (page: PageKey, options?: { runId?: string }) => void }) {
  const queryClient = useQueryClient();
  const [searchParams, setSearchParams] = useSearchParams();
  // The active conversation lives in the window URL (?thread=...) so refreshes,
  // browser back/forward and links opened in another window all resolve to the
  // same conversation instead of silently starting a fresh chat.
  const activeThreadId = searchParams.get("thread");
  const [draft, setDraft] = useState("");
  const [search, setSearch] = useState("");
  const [configOpen, setConfigOpen] = useState(false);
  const [config, setConfig] = useState<ChatConfig | null>(null);
  const [live, setLive] = useState<LiveTurn | null>(null);
  const [liveRunId, setLiveRunId] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [decidingRunId, setDecidingRunId] = useState<string | null>(null);
  const [decisionErrors, setDecisionErrors] = useState<Record<string, string>>({});
  const [deletingThreadId, setDeletingThreadId] = useState<string | null>(null);
  const [threadActionError, setThreadActionError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  const runsQuery = useQuery({ queryKey: ["chat", "runs"], queryFn: () => trainingAgentApi.list(100), refetchInterval: 5_000 });
  const threadsQuery = useQuery({ queryKey: ["chat", "threads"], queryFn: () => trainingAgentApi.threads(100), refetchInterval: 5_000 });
  const threadDetailQuery = useQuery({
    queryKey: ["chat", "thread", activeThreadId],
    queryFn: () => trainingAgentApi.thread(activeThreadId as string),
    enabled: Boolean(activeThreadId),
    refetchInterval: 5_000,
    retry: false,
  });
  const datasetsQuery = useQuery({ queryKey: ["chat", "datasets"], queryFn: () => datasetApi.list() });
  const decisionSpaceQuery = useQuery({ queryKey: ["chat", "decision-space"], queryFn: () => trainingAgentApi.decisionSpace() });
  const datasets = datasetsQuery.data ?? [];
  const decisionSpace = decisionSpaceQuery.data ?? null;
  const runs = runsQuery.data ?? [];
  const serverThreads = threadsQuery.data ?? [];
  const threads = useMemo(() => {
    const merged = new Map<string, TrainingAgentThread>();
    // The thread API already reconciles historical runs; derive shells from runs
    // only while it is unavailable so deleted conversations cannot reappear here.
    if (!threadsQuery.isSuccess) {
      for (const item of fallbackThreads(runs)) merged.set(item.thread_id, item);
    }
    for (const item of serverThreads) merged.set(item.thread_id, item);
    return [...merged.values()].sort((a, b) => b.updated_at.localeCompare(a.updated_at));
  }, [runs, serverThreads, threadsQuery.isSuccess]);
  const activeThread = threads.find((item) => item.thread_id === activeThreadId)
    ?? threadDetailQuery.data?.thread
    ?? null;
  const threadListed = Boolean(activeThreadId) && threads.some((item) => item.thread_id === activeThreadId);
  // A deleted thread keeps its historical runs in the run center, so its URL
  // must be rejected instead of rebuilding the transcript from those runs.
  const threadGone = Boolean(activeThreadId)
    && threadsQuery.isSuccess
    && !live
    && threadDetailQuery.isError
    && !threadListed;
  const activeThreadRuns = useMemo(() => {
    if (!activeThreadId || threadGone) return [];
    const byId = new Map<string, TrainingAgentRun>();
    for (const run of threadDetailQuery.data?.runs ?? []) byId.set(run.run_id, run);
    for (const run of runs) {
      if ((run.request?.thread_id || run.request?.campaign_id) !== activeThreadId) continue;
      const existing = byId.get(run.run_id);
      if (!existing || run.updated_at >= existing.updated_at) byId.set(run.run_id, run);
    }
    return [...byId.values()].sort((a, b) => a.created_at.localeCompare(b.created_at));
  }, [runs, activeThreadId, threadDetailQuery.data, threadGone]);
  const continuedIds = useMemo(() => continuedRunIds(activeThreadRuns), [activeThreadRuns]);
  const filteredThreads = useMemo(() => {
    const query = search.trim().toLowerCase();
    return query ? threads.filter((item) => item.title.toLowerCase().includes(query) || item.thread_id.toLowerCase().includes(query)) : threads;
  }, [threads, search]);

  const selectThread = (threadId: string | null, options?: { replace?: boolean }) => {
    setThreadActionError(null);
    const next = new URLSearchParams(searchParams);
    if (threadId) next.set("thread", threadId);
    else next.delete("thread");
    setSearchParams(next, { replace: options?.replace ?? false });
    try {
      if (threadId) window.localStorage.setItem(CHAT_THREAD_STORAGE_KEY, threadId);
      else window.localStorage.removeItem(CHAT_THREAD_STORAGE_KEY);
    } catch {
      // Remembering the active conversation is best-effort.
    }
  };

  useEffect(() => {
    if (!config && datasets.length) setConfig(defaultChatConfig(datasets, decisionSpace));
  }, [config, datasets, decisionSpace]);
  useEffect(() => () => abortRef.current?.abort(), []);
  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [activeThreadId, activeThreadRuns.length, live?.activities.length]);

  // Every thread that reaches the URL (deep link, reload, another window, or
  // the conversation rail) becomes this window's remembered conversation.
  useEffect(() => {
    if (!activeThreadId) return;
    try {
      window.localStorage.setItem(CHAT_THREAD_STORAGE_KEY, activeThreadId);
    } catch {
      // Remembering the active conversation is best-effort.
    }
  }, [activeThreadId]);

  // Opening /chat without ?thread= resumes the conversation this window was last in.
  useEffect(() => {
    if (activeThreadId || !threadsQuery.isSuccess) return;
    let remembered: string | null = null;
    try {
      remembered = window.localStorage.getItem(CHAT_THREAD_STORAGE_KEY);
    } catch {
      return;
    }
    if (!remembered) return;
    if (threads.some((item) => item.thread_id === remembered)) {
      const next = new URLSearchParams(searchParams);
      next.set("thread", remembered);
      setSearchParams(next, { replace: true });
      return;
    }
    try {
      window.localStorage.removeItem(CHAT_THREAD_STORAGE_KEY);
    } catch {
      // ignore storage failures
    }
  }, [activeThreadId, searchParams, setSearchParams, threads, threadsQuery.isSuccess]);

  const missingActiveThread = threadGone && !activeThread;
  useEffect(() => {
    if (!missingActiveThread) return;
    try {
      window.localStorage.removeItem(CHAT_THREAD_STORAGE_KEY);
    } catch {
      // ignore storage failures
    }
    const next = new URLSearchParams(searchParams);
    next.delete("thread");
    setSearchParams(next, { replace: true });
  }, [missingActiveThread, searchParams, setSearchParams]);

  const currentConfig = config ?? defaultChatConfig(datasets, decisionSpace);

  const pushActivity = (activity: Activity) => {
    setLive((prev) => prev ? { ...prev, activities: [...prev.activities, activity] } : prev);
  };

  const submit = async () => {
    const objective = draft.trim();
    if (!objective || submitting) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const lastRun = activeThreadRuns[activeThreadRuns.length - 1];
    const baseConfig = lastRun ? contextFromRun(lastRun, currentConfig) : currentConfig;
    const resolved = parseChatPrompt(objective, baseConfig, datasets, decisionSpace);
    const threadId = activeThreadId ?? newThreadId();
    // Each chat turn submits a self-contained one-round request. Reusing the
    // previous run's campaign id would hit the campaign's immutable budget and
    // terminal state once an earlier turn already trained. Continuity lives in
    // the thread memory instead.
    const campaignId = newCampaignId();
    const payload = buildChatRequest(objective, resolved, campaignId, threadId);
    setSubmitting(true);
    setDraft("");
    setConfig(resolved);
    // Bind the new conversation to the URL immediately so a refresh or another
    // window opened on this URL resumes the same conversation.
    selectThread(threadId, { replace: true });
    setLiveRunId(null);
    setLive({ objective, config: resolved, activities: [], status: "正在连接 Agent" });
    try {
      const finished = await trainingAgentApi.stream(payload, {
        onConnected: (connected) => {
          setLiveRunId(connected.run_id);
          setLive((prev) => prev ? { ...prev, status: "已连接，准备决策环境" } : prev);
          void threadsQuery.refetch();
        },
        onStage: (stage) => pushActivity({ kind: "stage", label: stage.label }),
        onToken: (text) => { if (text) pushActivity({ kind: "text", text }); },
        onTool: (tool) => pushActivity({
          kind: "tool",
          name: tool.name,
          outcome: tool.outcome,
          detail: formatJson(tool.result ?? (tool.error ? { error: tool.error } : null)),
        }),
        onReasoning: (event) => pushActivity({ kind: "reasoning", node: event.node, summary: event.summary }),
        onDecision: ({ plan }) => setLive((prev) => prev ? { ...prev, plan } : prev),
      }, controller.signal);
      if (finished.error) setLive((prev) => prev ? { ...prev, error: finished.error, status: STATUS_LABEL[finished.status] } : prev);
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        setLive((prev) => prev ? {
          ...prev,
          status: "连接中断",
          error: error instanceof Error ? error.message : "Agent 运行失败",
        } : prev);
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      setSubmitting(false);
      await Promise.all([runsQuery.refetch(), threadsQuery.refetch()]);
      void queryClient.invalidateQueries({ queryKey: ["chat", "thread"] });
      setLive(null);
      setLiveRunId(null);
      window.requestAnimationFrame(() => inputRef.current?.focus());
    }
  };

  const decideRun = async (runId: string, decision: "approve" | "reject") => {
    if (decidingRunId) return;
    setDecidingRunId(runId);
    setDecisionErrors((prev) => {
      const next = { ...prev };
      delete next[runId];
      return next;
    });
    try {
      await trainingAgentApi.decideApproval(runId, decision);
      await Promise.all([runsQuery.refetch(), threadsQuery.refetch()]);
      void queryClient.invalidateQueries({ queryKey: ["chat", "thread"] });
      window.setTimeout(() => {
        void runsQuery.refetch();
        void threadsQuery.refetch();
        void queryClient.invalidateQueries({ queryKey: ["chat", "thread"] });
      }, 1_500);
    } catch (error) {
      setDecisionErrors((prev) => ({
        ...prev,
        [runId]: error instanceof Error ? error.message : "审批操作失败",
      }));
    } finally {
      setDecidingRunId(null);
    }
  };

  const startNewThread = () => {
    abortRef.current?.abort();
    setLive(null);
    setLiveRunId(null);
    setDraft("");
    setConfig(defaultChatConfig(datasets, decisionSpace));
    selectThread(null);
    window.requestAnimationFrame(() => inputRef.current?.focus());
  };

  const removeThread = async (thread: TrainingAgentThread) => {
    if (deletingThreadId) return;
    const confirmed = window.confirm(
      `删除对话「${thread.title}」？\n将清除该会话的消息记忆；历史运行记录仍保留在运行中心。`,
    );
    if (!confirmed) return;
    setDeletingThreadId(thread.thread_id);
    setThreadActionError(null);
    try {
      await trainingAgentApi.deleteThread(thread.thread_id);
      queryClient.setQueryData<TrainingAgentThread[]>(["chat", "threads"], (current) =>
        (current ?? []).filter((item) => item.thread_id !== thread.thread_id),
      );
      queryClient.removeQueries({ queryKey: ["chat", "thread", thread.thread_id] });
      if (thread.thread_id === activeThreadId) startNewThread();
      await Promise.all([threadsQuery.refetch(), runsQuery.refetch()]);
    } catch (error) {
      setThreadActionError(error instanceof Error ? error.message : "删除对话失败");
    } finally {
      setDeletingThreadId(null);
    }
  };

  const suggestions = [
    "只规划：用现有数据集跑一次 2 轮漏水检测训练方案",
    "执行：训练 2 轮，batch 8，输出开发集评估与复盘",
    "查看当前数据集与决策空间约束，给出下一步实验建议",
  ];

  return (
    <div className="page chat-page">
      <aside className="codex-rail">
        <div className="codex-rail__top">
          <button type="button" className="codex-new" onClick={startNewThread}>
            <Plus size={15} aria-hidden="true" /> 新建对话
          </button>
          <label className="codex-search">
            <Search size={14} aria-hidden="true" />
            <input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="搜索会话"
              aria-label="搜索会话"
            />
            {search && <button type="button" onClick={() => setSearch("")} aria-label="清除搜索"><X size={13} /></button>}
          </label>
        </div>
        {threadActionError && <p className="codex-rail__error" role="alert">{threadActionError}</p>}
        <div className="codex-rail__list">
          {filteredThreads.map((thread) => {
            const threadStatus = (thread.last_status ?? "planned") as TrainingAgentRun["status"];
            const active = thread.thread_id === activeThreadId;
            return (
              <div key={thread.thread_id} className={`codex-thread-row${active ? " active" : ""}`}>
                <button
                  type="button"
                  className={`codex-thread${active ? " active" : ""}`}
                  aria-current={active ? "true" : undefined}
                  onClick={() => {
                    abortRef.current?.abort();
                    setLive(null);
                    setLiveRunId(null);
                    selectThread(thread.thread_id);
                  }}
                >
                  <span className="codex-thread__title">{thread.title}</span>
                  <span className="codex-thread__meta">
                    <span className={`codex-dot codex-dot--${statusTone(threadStatus)}`} aria-hidden="true" />
                    {STATUS_LABEL[threadStatus] ?? threadStatus} · {formatTime(thread.updated_at)} · {thread.run_count} 轮
                  </span>
                </button>
                <button
                  type="button"
                  className="codex-thread__delete"
                  aria-label={`删除对话：${thread.title}`}
                  title="删除对话"
                  disabled={deletingThreadId === thread.thread_id}
                  onClick={(event) => {
                    event.stopPropagation();
                    void removeThread(thread);
                  }}
                >
                  {deletingThreadId === thread.thread_id
                    ? <Loader2 size={13} className="codex-spin" aria-hidden="true" />
                    : <Trash2 size={13} aria-hidden="true" />}
                </button>
              </div>
            );
          })}
          {!filteredThreads.length && <p className="codex-rail__empty">暂无历史会话</p>}
        </div>
        <div className="codex-rail__footer">
          <Database size={13} aria-hidden="true" />
          <span>{datasets.length} 个已注册数据集 · 决策空间 v{decisionSpace?.version ?? "—"}</span>
        </div>
      </aside>

      <section className="codex-main">
        <header className="codex-header">
          <div className="codex-header__title">
            <strong>{activeThread?.title ?? (activeThreadId ? "正在打开会话…" : "新对话")}</strong>
            <span>
              {activeThread
                ? `${activeThread.run_count} 次 Agent 运行 · ${activeThread.message_count} 条会话记忆 · ${activeThread.thread_id}`
                : "用自然语言驱动受控 YOLO 训练 Agent"}
            </span>
          </div>
          <div className="codex-header__actions">
            <span className="codex-chip codex-chip--mode">{currentConfig.mode === "execute" ? "执行模式" : "规划模式"}</span>
            <button type="button" className="codex-ghost" onClick={() => onNavigate("agent-run")}>运行中心 ↗</button>
          </div>
        </header>

        <div className="codex-scroll" ref={scrollRef}>
          <div className="codex-conversation">
            {activeThreadRuns
              .filter((run) => !(live && liveRunId === run.run_id))
              .map((run) => (
                <RunTurn
                  key={run.run_id}
                  run={run}
                  datasets={datasets}
                  continued={continuedIds.has(run.run_id)}
                  onOpenRun={() => onNavigate("agent-run", { runId: run.run_id })}
                  onDecide={(decision) => void decideRun(run.run_id, decision)}
                  deciding={decidingRunId === run.run_id}
                  decisionError={decisionErrors[run.run_id]}
                />
              ))}
            {live && <LiveTurnView turn={live} datasets={datasets} />}
            {Boolean(activeThreadId) && !activeThread && !activeThreadRuns.length && !live && (
              <div className="codex-thread-status" role="status">正在恢复会话…</div>
            )}
            {!activeThreadId && !live && (
              <div className="codex-welcome">
                <div className="codex-welcome__mark"><Sparkles size={22} aria-hidden="true" /></div>
                <h2>今天想让 Agent 做什么？</h2>
                <p>输入目标，系统会按已批准的决策空间规划并受控执行；所有工具调用、参数与复盘都会留痕。</p>
                <div className="codex-suggestions">
                  {suggestions.map((item) => (
                    <button type="button" key={item} onClick={() => { setDraft(item); inputRef.current?.focus(); }}>
                      {item}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="codex-composer-wrap">
          {configOpen && (
            <div className="codex-config" aria-label="Agent 运行参数">
              <div className="codex-config__head">
                <strong>运行参数</strong>
                <button type="button" onClick={() => setConfigOpen(false)} aria-label="关闭参数"><X size={14} /></button>
              </div>
              <div className="codex-config__grid">
                <label>任务
                  <select value={currentConfig.task} onChange={(event) => setConfig({ ...currentConfig, task: event.target.value as ChatConfig["task"] })}>
                    {TASK_OPTIONS.map((task) => <option key={task} value={task}>{task}</option>)}
                  </select>
                </label>
                <label>训练数据集
                  <select value={currentConfig.datasetId} onChange={(event) => setConfig({ ...currentConfig, datasetId: event.target.value })}>
                    <option value="">由 Agent 自动选择</option>
                    {datasets.filter((item) => item.task === currentConfig.task && item.purpose !== "holdout").map((item) => (
                      <option key={item.dataset_id} value={item.dataset_id}>{item.dataset_id} · {item.sample_count} 样本</option>
                    ))}
                  </select>
                </label>
                <label>开发验证集
                  <select value={currentConfig.developmentDatasetId} onChange={(event) => setConfig({ ...currentConfig, developmentDatasetId: event.target.value })}>
                    <option value="">不由前端指定</option>
                    {datasets.filter((item) => item.task === currentConfig.task).map((item) => (
                      <option key={item.dataset_id} value={item.dataset_id}>{item.dataset_id}</option>
                    ))}
                  </select>
                </label>
                <label>发布盲测集
                  <select value={currentConfig.releaseHoldoutDatasetId} onChange={(event) => setConfig({ ...currentConfig, releaseHoldoutDatasetId: event.target.value })}>
                    <option value="">不由前端指定</option>
                    {datasets.filter((item) => item.task === currentConfig.task && item.evaluation_role === "release").map((item) => (
                      <option key={item.dataset_id} value={item.dataset_id}>{item.dataset_id}</option>
                    ))}
                  </select>
                </label>
                <label>最大轮数
                  <input type="number" min={1} max={500} value={currentConfig.maxEpochs} onChange={(event) => setConfig({ ...currentConfig, maxEpochs: Math.max(1, Number(event.target.value) || 1) })} />
                </label>
                <label>最大 batch
                  <input type="number" min={1} max={256} value={currentConfig.maxBatch} onChange={(event) => setConfig({ ...currentConfig, maxBatch: Math.max(1, Number(event.target.value) || 1) })} />
                </label>
                <label>评估协议
                  <select value={currentConfig.evaluationProtocol} onChange={(event) => setConfig({ ...currentConfig, evaluationProtocol: event.target.value as ChatConfig["evaluationProtocol"] })}>
                    <option value="separated_v2">separated_v2（三重隔离）</option>
                    <option value="auto">auto</option>
                  </select>
                </label>
                <label className="codex-config__check">
                  <input type="checkbox" checked={currentConfig.useLlmPlanner} onChange={(event) => setConfig({ ...currentConfig, useLlmPlanner: event.target.checked })} />
                  启用 LLM 规划器
                </label>
              </div>
            </div>
          )}
          <div className="codex-composer">
            <textarea
              ref={inputRef}
              rows={2}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault();
                  void submit();
                }
              }}
              placeholder="描述训练目标、数据集或约束，例如：执行 2 轮漏水检测训练，batch 8"
              aria-label="给 Agent 的消息"
              disabled={submitting}
            />
            <div className="codex-composer__bar">
              <div className="codex-composer__modes">
                <button
                  type="button"
                  className={currentConfig.mode === "plan" ? "active" : ""}
                  onClick={() => setConfig({ ...currentConfig, mode: "plan" })}
                >规划</button>
                <button
                  type="button"
                  className={currentConfig.mode === "execute" ? "active" : ""}
                  onClick={() => setConfig({ ...currentConfig, mode: "execute" })}
                >执行</button>
                <button
                  type="button"
                  className={`codex-config-toggle${configOpen ? " active" : ""}`}
                  onClick={() => setConfigOpen((value) => !value)}
                  aria-expanded={configOpen}
                ><SlidersHorizontal size={13} aria-hidden="true" /> 参数</button>
              </div>
              <div className="codex-composer__send">
                <span>Enter 发送 · Shift+Enter 换行</span>
                {submitting ? (
                  <button type="button" className="codex-send codex-send--stop" onClick={() => abortRef.current?.abort()} aria-label="停止">
                    <Square size={14} fill="currentColor" aria-hidden="true" />
                  </button>
                ) : (
                  <button type="button" className="codex-send" onClick={() => void submit()} disabled={!draft.trim()} aria-label="发送">
                    <ArrowUp size={16} aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
