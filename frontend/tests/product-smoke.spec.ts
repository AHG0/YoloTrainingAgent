import { expect, test } from "@playwright/test";

const routes = ["dashboard", "chat", "agent-run", "experiments", "benchmarks", "trainer", "eval-report"] as const;

for (const route of routes) {
  test(`${route} renders without product-shell regressions`, async ({ page }) => {
    const pageErrors: string[] = [];
    const consoleWarnings: string[] = [];
    page.on("pageerror", (error) => pageErrors.push(error.message));
    page.on("console", (message) => {
      if (["warning", "error"].includes(message.type())) consoleWarnings.push(message.text());
    });
    await page.goto(`/#/${route}`);
    await expect(page.locator("main")).toBeVisible();
    await expect(page.locator(".page")).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText("页面加载中…")).toHaveCount(0);
    await expect(page.locator("main")).toHaveAttribute("aria-label", /.+/);
    await expect.poll(() => page.evaluate(
      () => document.documentElement.scrollWidth <= document.documentElement.clientWidth,
    )).toBe(true);
    expect(pageErrors).toEqual([]);
    expect(consoleWarnings).toEqual([]);
  });
}

test("mobile navigation exposes every product area and restores focus", async ({ page, isMobile }) => {
  test.skip(!isMobile, "mobile navigation contract");
  await page.goto("/#/dashboard");
  const trigger = page.getByRole("button", { name: "打开导航" });
  await trigger.click();
  const navigation = page.getByRole("navigation", { name: "主导航" });
  await expect(navigation.getByRole("button")).toHaveCount(7);
  await page.keyboard.press("Escape");
  await expect(trigger).toBeFocused();
});

test("agent responsibilities are addressable as independent product routes", async ({ page }) => {
  for (const [route, title] of [["agent-run", "自主训练"], ["experiments", "实验记录"], ["benchmarks", "对照验证"]] as const) {
    await page.goto(`/#/${route}`);
    await expect(page.locator(".topbar__title strong")).toHaveText(title);
  }
});

test("legacy training-agent route redirects to the run center", async ({ page }) => {
  await page.goto("/#/training-agent");
  await expect(page).toHaveURL(/#\/agent-run$/);
  await expect(page.locator(".topbar__title strong")).toHaveText("自主训练");
});

test("run center submits a complete request while parameter panels stay collapsed", async ({ page }) => {
  const pageErrors: string[] = [];
  let submitted: Record<string, any> | null = null;
  page.on("pageerror", (error) => pageErrors.push(error.message));
  await page.route("**/api/training-agent/runs/stream", async (route) => {
    submitted = route.request().postDataJSON() as Record<string, any>;
    const now = new Date().toISOString();
    const run = {
      run_id: "train_agent_ui_contract",
      status: "planned",
      request: submitted,
      tool_calls: [],
      decision_context: {},
      created_at: now,
      updated_at: now,
    };
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: `id: 1\nevent: connected\ndata: {"run_id":"train_agent_ui_contract","status":"planning"}\n\nid: 2\nevent: result\ndata: ${JSON.stringify(run)}\n\n`,
    });
  });

  await page.goto("/#/agent-run");
  const submit = page.locator('.training-run-config button[type="submit"]');
  await expect(submit).toBeEnabled();
  await submit.click();
  await expect.poll(() => submitted).not.toBeNull();

  expect(submitted?.constraints).toMatchObject({ max_epochs: 20, max_batch: 16, device: "auto", seed: 0 });
  expect(submitted?.experiment_budget).toMatchObject({ max_rounds: 3, max_total_epochs: 150 });
  await expect(page.locator(".training-harness__item")).toHaveCount(5);
  await expect(page.getByText("本次运行保障", { exact: true })).toBeVisible();
  expect(pageErrors).toEqual([]);
});

test("a terminal job behind a submitted history record does not lock the next run", async ({ page }) => {
  const now = new Date().toISOString();
  const run = {
    run_id: "train_agent_terminal_history",
    status: "submitted",
    job_id: "job_terminal_history",
    request: { task: "water_leak", objective: "history", mode: "execute", use_llm_planner: true },
    tool_calls: [],
    decision_context: {},
    created_at: now,
    updated_at: now,
  };
  await page.route("**/api/training-agent/runs?limit=100", (route) => route.fulfill({ json: [run] }));
  await page.route("**/api/training-agent/runs/train_agent_terminal_history?refresh=true", (route) => route.fulfill({ json: run }));
  await page.route("**/api/trainer/jobs/job_terminal_history", (route) => route.fulfill({
    json: { job_id: "job_terminal_history", status: "succeeded", progress: { epoch: 1, total_epochs: 1 } },
  }));
  await page.route("**/api/trainer/jobs/job_terminal_history/logs?**", (route) => route.fulfill({
    json: { job_id: "job_terminal_history", lines: [] },
  }));

  await page.goto("/#/agent-run");
  await expect(page.locator('.training-run-config button[type="submit"]')).toBeEnabled();
});

test("experiment details keep their selection while run, job, and log queries refresh", async ({ page }) => {
  const now = new Date().toISOString();
  const run = {
    run_id: "train_agent_query_contract",
    status: "completed",
    job_id: "job_query_contract",
    request: { task: "water_leak", objective: "query contract", mode: "execute", use_llm_planner: true },
    tool_calls: [],
    decision_context: {},
    created_at: now,
    updated_at: now,
  };
  let listRequests = 0;
  await page.route("**/api/training-agent/runs?limit=100", (route) => {
    listRequests += 1;
    return route.fulfill({ json: [run] });
  });
  await page.route("**/api/training-agent/runs/train_agent_query_contract?refresh=true", (route) => route.fulfill({ json: run }));
  await page.route("**/api/trainer/jobs/job_query_contract", (route) => route.fulfill({
    json: {
      job_id: "job_query_contract",
      status: "succeeded",
      progress: { epoch: 1, total_epochs: 1 },
      result_metrics: { map50_95: 0.42 },
    },
  }));
  await page.route("**/api/trainer/jobs/job_query_contract/logs?**", (route) => route.fulfill({
    json: { job_id: "job_query_contract", lines: ["Epoch 1/1 map50_95=0.42"] },
  }));

  await page.goto("/#/experiments");
  const selectedHistory = page.getByRole("button", { name: /train_agent_query_contract/ });
  await expect(selectedHistory).toHaveAttribute("aria-current", "true");
  await expect(page.getByText("Epoch 1/1 map50_95=0.42")).toBeVisible();
  await page.getByRole("button", { name: "刷新" }).first().click();
  await expect.poll(() => listRequests).toBeGreaterThan(1);
  await expect(selectedHistory).toHaveAttribute("aria-current", "true");
});

test("benchmark page exposes the Agent stability harness without a new navigation area", async ({ page }) => {
  await page.goto("/#/benchmarks");
  await page.getByText("Agent 稳定性", { exact: true }).click();
  await expect(page.getByText("用冻结证据验证 Agent 改动")).toBeVisible();
  await expect(page.getByRole("heading", { name: "建立稳定性案例" })).toBeVisible();
  await expect(page.getByText("稳定性案例", { exact: true }).first()).toBeVisible();
});

test("chat page turns a natural-language prompt into a real streaming agent run", async ({ page }) => {
  const now = new Date().toISOString();
  let submitted: Record<string, any> | null = null;
  const submissions: Array<Record<string, any>> = [];
  let runs: Array<Record<string, any>> = [];
  await page.route("**/api/datasets", (route) => route.fulfill({ json: [
    { dataset_id: "ds_chat_train", task: "water_leak", purpose: "training", evaluation_role: "none", sample_count: 120, blind: false, is_holdout_locked: false },
    { dataset_id: "ds_chat_dev", task: "water_leak", purpose: "holdout", evaluation_role: "development", sample_count: 30, blind: false, is_holdout_locked: true },
    { dataset_id: "ds_chat_release", task: "water_leak", purpose: "holdout", evaluation_role: "release", sample_count: 30, blind: true, is_holdout_locked: true },
  ] }));
  await page.route("**/api/training-agent/decision-space", (route) => route.fulfill({ json: {
    version: "1", parameters: { epochs: { minimum: 1, maximum: 20 }, batch: { minimum: 1, maximum: 16 } }, safeguards: [],
  } }));
  await page.route("**/api/training-agent/runs?limit=100", (route) => route.fulfill({ json: runs }));
  await page.route("**/api/training-agent/threads?limit=100", (route) => {
    const threads = runs.map((run) => ({
      thread_id: run.request?.thread_id ?? run.request?.campaign_id ?? run.run_id,
      title: run.request?.objective ?? run.run_id,
      task: run.request?.task ?? "water_leak",
      created_at: run.created_at,
      updated_at: run.updated_at,
      last_run_id: run.run_id,
      last_status: run.status,
      run_ids: [run.run_id],
      run_count: 1,
      message_count: 2,
      summary: "",
      summarized_message_count: 0,
    }));
    return route.fulfill({ json: threads });
  });
  await page.route("**/api/training-agent/threads/*", (route) => {
    const threadId = decodeURIComponent(new URL(route.request().url()).pathname.split("/").pop() ?? "");
    const threadRuns = runs.filter((run) => (run.request?.thread_id ?? run.request?.campaign_id ?? run.run_id) === threadId);
    return route.fulfill({ json: {
      thread: {
        thread_id: threadId, title: threadRuns[0]?.request?.objective ?? threadId, task: "water_leak",
        created_at: now, updated_at: now, last_run_id: threadRuns[threadRuns.length - 1]?.run_id ?? null,
        last_status: threadRuns[threadRuns.length - 1]?.status ?? null, run_ids: threadRuns.map((run) => run.run_id),
        run_count: threadRuns.length, message_count: threadRuns.length * 2, summary: "", summarized_message_count: 0,
      },
      messages: [], runs: threadRuns,
    } });
  });
  await page.route("**/api/training-agent/runs/stream", async (route) => {
    submitted = route.request().postDataJSON() as Record<string, any>;
    submissions.push(submitted);
    const run = {
      run_id: "train_agent_chat_contract", status: "planned", request: submitted,
      plan: {
        task: "water_leak", objective: submitted.objective, planner: "agent", planner_rationale: "依据决策空间校验",
        dataset: { dataset_id: "ds_chat_train", score: 1, reasons: [], rejected_candidates: [] },
        hyper_params: { base_weights: "yolov8n.pt", epochs: 2, batch: 8 }, safeguards: [],
      },
      tool_calls: [{ tool: "discover_datasets", arguments: {}, outcome: "succeeded", summary: "已发现数据集", result: { count: 3 } }],
      created_at: now, updated_at: now,
    };
    runs = [run];
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: [
        'id: 1\nevent: connected\ndata: {"run_id":"train_agent_chat_contract","status":"planning"}\n\n',
        'id: 2\nevent: stage\ndata: {"key":"discover","label":"发现数据集"}\n\n',
        'id: 3\nevent: tool\ndata: {"name":"discover_datasets","outcome":"succeeded","arguments":{},"result":{"count":3}}\n\n',
        `id: 4\nevent: decision\ndata: {"plan":${JSON.stringify(run.plan)}}\n\n`,
        `id: 5\nevent: result\ndata: ${JSON.stringify(run)}\n\n`,
      ].join(""),
    });
  });

  await page.goto("/#/chat");
  await expect(page.getByRole("heading", { name: "今天想让 Agent 做什么？" })).toBeVisible();
  const prompt = "执行：训练 2 轮，batch 8";
  await page.getByRole("textbox", { name: "给 Agent 的消息" }).fill(prompt);
  await page.getByRole("button", { name: "发送" }).click();
  await expect.poll(() => submitted).not.toBeNull();

  expect(submitted?.objective).toBe(prompt);
  expect(submitted?.mode).toBe("execute");
  expect(submitted?.thread_id).toMatch(/^thread_/);
  expect(submitted?.constraints).toMatchObject({ max_epochs: 2, max_batch: 8 });
  expect(submitted?.dataset_id).toBe("ds_chat_train");
  expect(submitted?.development_dataset_id).toBe("ds_chat_dev");
  expect(submitted?.release_holdout_dataset_id).toBe("ds_chat_release");
  await expect.poll(() => page.url()).toContain(`thread=${submitted?.thread_id}`);
  await expect(page.getByText("discover_datasets")).toBeVisible();
  await expect(page.getByText("已校验训练方案")).toBeVisible();

  // A follow-up turn in the same conversation thread must start a fresh
  // campaign: the previous campaign already spent its immutable one-round
  // budget, and reusing it would make the next execute phase fail.
  await page.getByRole("textbox", { name: "给 Agent 的消息" }).fill("执行：训练 3 轮，batch 4");
  await page.getByRole("button", { name: "发送" }).click();
  await expect.poll(() => submissions.length).toBe(2);
  expect(submissions[1].thread_id).toBe(submissions[0].thread_id);
  expect(submissions[1].campaign_id).not.toBe(submissions[0].campaign_id);
  expect(submissions[1].campaign_id).toMatch(/^campaign_/);
});

test("chat approval gate pauses at plan and resumes execution after approval", async ({ page }) => {
  const now = new Date().toISOString();
  let runs: Array<Record<string, any>> = [];
  let approvalPayload: Record<string, any> | null = null;
  await page.route("**/api/datasets", (route) => route.fulfill({ json: [
    { dataset_id: "ds_chat_train", task: "water_leak", purpose: "training", evaluation_role: "none", sample_count: 120, blind: false, is_holdout_locked: false },
  ] }));
  await page.route("**/api/training-agent/decision-space", (route) => route.fulfill({ json: {
    version: "1", parameters: { epochs: { minimum: 1, maximum: 20 }, batch: { minimum: 1, maximum: 16 } }, safeguards: [],
  } }));
  await page.route("**/api/training-agent/runs?limit=100", (route) => route.fulfill({ json: runs }));
  await page.route("**/api/training-agent/threads?limit=100", (route) => {
    const threads = runs.map((run) => ({
      thread_id: run.request?.thread_id ?? run.request?.campaign_id ?? run.run_id,
      title: run.request?.objective ?? run.run_id,
      task: run.request?.task ?? "water_leak",
      created_at: run.created_at,
      updated_at: run.updated_at,
      last_run_id: run.run_id,
      last_status: run.status,
      run_ids: [run.run_id],
      run_count: 1,
      message_count: 2,
      summary: "",
      summarized_message_count: 0,
    }));
    return route.fulfill({ json: threads });
  });
  await page.route("**/api/training-agent/threads/*", (route) => {
    const threadId = decodeURIComponent(new URL(route.request().url()).pathname.split("/").pop() ?? "");
    const threadRuns = runs.filter((run) => (run.request?.thread_id ?? run.request?.campaign_id ?? run.run_id) === threadId);
    return route.fulfill({ json: {
      thread: {
        thread_id: threadId, title: threadRuns[0]?.request?.objective ?? threadId, task: "water_leak",
        created_at: now, updated_at: now, last_run_id: threadRuns[threadRuns.length - 1]?.run_id ?? null,
        last_status: threadRuns[threadRuns.length - 1]?.status ?? null, run_ids: threadRuns.map((run) => run.run_id),
        run_count: threadRuns.length, message_count: threadRuns.length * 2, summary: "", summarized_message_count: 0,
      },
      messages: [], runs: threadRuns,
    } });
  });
  await page.route("**/api/training-agent/runs/train_agent_chat_approval/approval", async (route) => {
    approvalPayload = route.request().postDataJSON() as Record<string, any>;
    const previous = runs[0];
    const updated = {
      ...previous,
      status: "executing",
      phase: "execute",
      approval: { ...previous.approval, status: "approved", decided_by: "operator", decided_at: now },
    };
    runs = [updated];
    await route.fulfill({ json: updated });
  });
  await page.route("**/api/training-agent/runs/stream", async (route) => {
    const submitted = route.request().postDataJSON() as Record<string, any>;
    const run = {
      run_id: "train_agent_chat_approval",
      status: "awaiting_approval",
      phase: "plan",
      request: submitted,
      approval: { approval_id: "approval_chat", stage: "execute", status: "pending", requested_at: now },
      plan: {
        task: "water_leak", objective: submitted.objective, planner: "agent", planner_rationale: "等待审批的冻结方案",
        dataset: { dataset_id: "ds_chat_train", score: 1, reasons: [], rejected_candidates: [] },
        hyper_params: { base_weights: "yolov8n.pt", epochs: 2, batch: 8 }, safeguards: [],
      },
      tool_calls: [],
      created_at: now, updated_at: now,
    };
    runs = [run];
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: [
        'id: 1\nevent: connected\ndata: {"run_id":"train_agent_chat_approval","status":"planning"}\n\n',
        `id: 2\nevent: result\ndata: ${JSON.stringify(run)}\n\n`,
      ].join(""),
    });
  });

  await page.goto("/#/chat");
  await page.getByRole("textbox", { name: "给 Agent 的消息" }).fill("执行：训练 2 轮，batch 8");
  await page.getByRole("button", { name: "发送" }).click();

  await expect(page.getByText("等待人工审批 · plan → execute")).toBeVisible();
  await expect(page.getByText("已校验训练方案")).toBeVisible();
  await page.getByRole("button", { name: "批准进入 execute" }).click();
  await expect.poll(() => approvalPayload).not.toBeNull();
  expect(approvalPayload?.decision).toBe("approve");
  await expect(page.locator(".codex-status").last()).toHaveText("执行中");
});

test("chat page restores persisted thread memory from the thread API", async ({ page, isMobile }) => {
  const now = new Date().toISOString();
  const run = {
    run_id: "train_agent_thread_history",
    status: "planned",
    request: {
      task: "water_leak", campaign_id: "campaign_thread_history", thread_id: "thread_history_contract",
      objective: "上一轮：训练 2 轮漏水检测", mode: "plan", use_llm_planner: true,
      constraints: { max_epochs: 2, max_batch: 8, device: "auto", seed: 0 },
    },
    plan: {
      task: "water_leak", objective: "上一轮：训练 2 轮漏水检测", planner: "agent", planner_rationale: "沿用上一轮配置",
      dataset: { dataset_id: "ds_chat_train", score: 1, reasons: [], rejected_candidates: [] },
      hyper_params: { base_weights: "yolov8n.pt", epochs: 2, batch: 8 }, safeguards: [],
    },
    tool_calls: [],
    created_at: now, updated_at: now,
  };
  await page.route("**/api/datasets", (route) => route.fulfill({ json: [
    { dataset_id: "ds_chat_train", task: "water_leak", purpose: "training", evaluation_role: "none", sample_count: 120, blind: false, is_holdout_locked: false },
  ] }));
  await page.route("**/api/training-agent/decision-space", (route) => route.fulfill({ json: {
    version: "1", parameters: { epochs: { minimum: 1, maximum: 20 }, batch: { minimum: 1, maximum: 16 } }, safeguards: [],
  } }));
  await page.route("**/api/training-agent/runs?limit=100", (route) => route.fulfill({ json: [run] }));
  await page.route("**/api/training-agent/threads?limit=100", (route) => route.fulfill({ json: [{
    thread_id: "thread_history_contract",
    title: "漏水检测 · 多轮记忆会话",
    task: "water_leak",
    created_at: now,
    updated_at: now,
    last_run_id: run.run_id,
    last_status: "planned",
    run_ids: [run.run_id],
    run_count: 1,
    message_count: 6,
    summary: "较早对话摘要：\n- 用户：更早的漏水实验",
    summarized_message_count: 2,
  }] }));
  await page.route("**/api/training-agent/threads/*", (route) => route.fulfill({ json: {
    thread: {
      thread_id: "thread_history_contract",
      title: "漏水检测 · 多轮记忆会话",
      task: "water_leak",
      created_at: now,
      updated_at: now,
      last_run_id: run.run_id,
      last_status: "planned",
      run_ids: [run.run_id],
      run_count: 1,
      message_count: 6,
      summary: "较早对话摘要：\n- 用户：更早的漏水实验",
      summarized_message_count: 2,
    },
    messages: [],
    runs: [run],
  } }));

  await page.goto("/#/chat");
  const threadButton = page.locator(".codex-thread").first();
  await expect(threadButton).toContainText("漏水检测 · 多轮记忆会话");
  await threadButton.click();
  await expect(page).toHaveURL(/#\/chat\?thread=thread_history_contract$/);
  await expect(page.locator(".codex-header__title strong")).toHaveText("漏水检测 · 多轮记忆会话");
  await expect(page.getByText(/6 条会话记忆/)).toBeVisible();
  await expect(page.getByText("已校验训练方案")).toBeVisible();

  if (!isMobile) {
    // Re-selecting the active sidebar entry must not drop ?thread=, and
    // leaving + returning to the chat area must restore the same thread.
    await page.locator(".sidebar .nav-item", { hasText: "Agent 对话" }).click();
    await expect(page).toHaveURL(/#\/chat\?thread=thread_history_contract$/);
    await expect(page.getByText("已校验训练方案")).toBeVisible();

    await page.locator(".sidebar .nav-item", { hasText: "系统总览" }).click();
    await expect(page).toHaveURL(/#\/dashboard$/);
    await page.locator(".sidebar .nav-item", { hasText: "Agent 对话" }).click();
    await expect(page).toHaveURL(/#\/chat\?thread=thread_history_contract$/);
    await expect(page.locator(".codex-header__title strong")).toHaveText("漏水检测 · 多轮记忆会话");
    await expect(page.getByText("已校验训练方案")).toBeVisible();
  }
});

test("auto-launched campaign rounds do not repeat the user's prompt in chat", async ({ page }) => {
  const now = new Date().toISOString();
  const objective = "第二轮：沿用上一轮的数据集和权重，再规划 2 轮";
  const baseRequest = {
    task: "water_leak", campaign_id: "campaign_legacy_continue", thread_id: "thread_legacy_continue",
    objective, mode: "plan", use_llm_planner: true,
    constraints: { max_epochs: 2, max_batch: 8, device: "auto", seed: 0 },
  };
  const plan = {
    task: "water_leak", objective, planner: "agent", planner_rationale: "沿用上一轮参数",
    dataset: { dataset_id: "ds_chat_train", score: 1, reasons: [], rejected_candidates: [] },
    hyper_params: { base_weights: "yolov8n.pt", epochs: 2, batch: 8 }, safeguards: [],
  };
  // Historical data shape: the child run has no marker, only the parent's
  // launch_next_experiment_round tool record identifies it as a continuation.
  const parent = {
    run_id: "train_agent_continue_parent", status: "completed", request: baseRequest, plan,
    tool_calls: [{
      tool: "launch_next_experiment_round", arguments: {}, outcome: "succeeded", summary: "launched child",
      result: { run_id: "train_agent_continue_child" },
    }],
    created_at: "2026-12-31T10:00:00+08:00", updated_at: "2026-12-31T10:04:00+08:00",
  };
  const child = {
    run_id: "train_agent_continue_child", status: "planned", request: baseRequest, plan,
    tool_calls: [], created_at: "2026-12-31T10:05:00+08:00", updated_at: "2026-12-31T10:06:00+08:00",
  };
  const thread = {
    thread_id: "thread_legacy_continue", title: objective, task: "water_leak",
    created_at: parent.created_at, updated_at: child.updated_at,
    last_run_id: child.run_id, last_status: "planned",
    run_ids: [parent.run_id, child.run_id], run_count: 2, message_count: 3,
    summary: "", summarized_message_count: 0,
  };
  await page.route("**/api/datasets", (route) => route.fulfill({ json: [
    { dataset_id: "ds_chat_train", task: "water_leak", purpose: "training", evaluation_role: "none", sample_count: 120, blind: false, is_holdout_locked: false },
  ] }));
  await page.route("**/api/training-agent/decision-space", (route) => route.fulfill({ json: {
    version: "1", parameters: { epochs: { minimum: 1, maximum: 20 }, batch: { minimum: 1, maximum: 16 } }, safeguards: [],
  } }));
  await page.route("**/api/training-agent/runs?limit=100", (route) => route.fulfill({ json: [parent, child] }));
  await page.route("**/api/training-agent/threads?limit=100", (route) => route.fulfill({ json: [thread] }));
  await page.route("**/api/training-agent/threads/*", (route) => route.fulfill({ json: {
    thread,
    messages: [
      { message_id: `${parent.run_id}_user`, thread_id: thread.thread_id, role: "user", content: objective, run_id: parent.run_id, created_at: parent.created_at },
      { message_id: `${parent.run_id}_assistant`, thread_id: thread.thread_id, role: "assistant", content: "已提交训练", run_id: parent.run_id, created_at: parent.updated_at },
      { message_id: `${child.run_id}_assistant`, thread_id: thread.thread_id, role: "assistant", content: "已出方案", run_id: child.run_id, created_at: child.updated_at },
    ],
    runs: [parent, child],
  } }));

  await page.goto("/#/chat?thread=thread_legacy_continue");
  await expect(page.locator(".codex-header__title strong")).toHaveText(objective);
  await expect(page.locator(".codex-msg--user")).toHaveCount(1);
  await expect(page.locator(".codex-msg--user p")).toHaveText(objective);
  await expect(page.locator(".codex-continuation")).toHaveCount(1);
  await expect(page.locator(".codex-continuation")).toContainText("自动续跑");
  await expect(page.locator(".codex-msg--assistant")).toHaveCount(2);
});

test("run detail keeps polling while the approved execute phase is running", async ({ page }) => {
  const now = new Date().toISOString();
  const executingRun = {
    run_id: "train_agent_executing",
    status: "executing",
    request: { task: "water_leak", objective: "执行审批后的训练", mode: "execute", use_llm_planner: true, thread_id: "thread_executing" },
    tool_calls: [],
    decision_context: {},
    created_at: now,
    updated_at: now,
  };
  let detailRequests = 0;
  await page.route("**/api/datasets", (route) => route.fulfill({ json: [] }));
  await page.route("**/api/training-agent/decision-space", (route) => route.fulfill({ json: { version: "1", parameters: {}, safeguards: [] } }));
  await page.route("**/api/training-agent/runs?limit=100", (route) => route.fulfill({ json: [executingRun] }));
  await page.route("**/api/training-agent/runs/train_agent_executing?refresh=true", (route) => {
    detailRequests += 1;
    return route.fulfill({ json: detailRequests >= 2 ? { ...executingRun, status: "completed" } : executingRun });
  });

  await page.goto("/#/agent-run?run=train_agent_executing");
  await expect(page.locator(".training-agent-run-status")).toContainText("执行中");
  await expect.poll(() => detailRequests, { timeout: 15_000 }).toBeGreaterThanOrEqual(2);
  await expect(page.locator(".training-agent-run-status")).toContainText("已完成");
});

test("chat conversation stays bound to the window URL across reload and navigation", async ({ page }) => {
  const now = new Date().toISOString();
  let runs: Array<Record<string, any>> = [];
  const detailFor = (threadId: string) => {
    const threadRuns = runs.filter((run) => (run.request?.thread_id ?? run.request?.campaign_id ?? run.run_id) === threadId);
    const latest = threadRuns[threadRuns.length - 1];
    return {
      thread: {
        thread_id: threadId,
        title: threadRuns[0]?.request?.objective ?? threadId,
        task: "water_leak",
        created_at: now,
        updated_at: now,
        last_run_id: latest?.run_id ?? null,
        last_status: latest?.status ?? null,
        run_ids: threadRuns.map((run) => run.run_id),
        run_count: threadRuns.length,
        message_count: threadRuns.length * 2,
        summary: "",
        summarized_message_count: 0,
      },
      messages: [],
      runs: threadRuns,
    };
  };
  await page.route("**/api/datasets", (route) => route.fulfill({ json: [
    { dataset_id: "ds_chat_train", task: "water_leak", purpose: "training", evaluation_role: "none", sample_count: 120, blind: false, is_holdout_locked: false },
  ] }));
  await page.route("**/api/training-agent/decision-space", (route) => route.fulfill({ json: {
    version: "1", parameters: { epochs: { minimum: 1, maximum: 20 }, batch: { minimum: 1, maximum: 16 } }, safeguards: [],
  } }));
  await page.route("**/api/training-agent/runs?limit=100", (route) => route.fulfill({ json: runs }));
  await page.route("**/api/training-agent/threads?limit=100", (route) => {
    const threads = runs.map((run) => ({
      ...detailFor(run.request?.thread_id ?? run.request?.campaign_id ?? run.run_id).thread,
    }));
    return route.fulfill({ json: threads });
  });
  await page.route("**/api/training-agent/threads/*", (route) => {
    const threadId = decodeURIComponent(new URL(route.request().url()).pathname.split("/").pop() ?? "");
    return route.fulfill({ json: detailFor(threadId) });
  });
  await page.route("**/api/training-agent/runs/stream", async (route) => {
    const submitted = route.request().postDataJSON() as Record<string, any>;
    const run = {
      run_id: "train_agent_chat_window",
      status: "planned",
      request: submitted,
      plan: {
        task: "water_leak", objective: submitted.objective, planner: "agent", planner_rationale: "绑定窗口的会话",
        dataset: { dataset_id: "ds_chat_train", score: 1, reasons: [], rejected_candidates: [] },
        hyper_params: { base_weights: "yolov8n.pt", epochs: 2, batch: 8 }, safeguards: [],
      },
      tool_calls: [],
      created_at: now, updated_at: now,
    };
    runs = [run];
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: [
        'id: 1\nevent: connected\ndata: {"run_id":"train_agent_chat_window","status":"planning"}\n\n',
        `id: 2\nevent: result\ndata: ${JSON.stringify(run)}\n\n`,
      ].join(""),
    });
  });

  await page.goto("/#/chat");
  await expect(page.getByRole("heading", { name: "今天想让 Agent 做什么？" })).toBeVisible();
  await page.getByRole("textbox", { name: "给 Agent 的消息" }).fill("只规划：训练 2 轮漏水检测方案");
  await page.getByRole("button", { name: "发送" }).click();
  await expect(page.getByText("已校验训练方案")).toBeVisible();
  const threadId = runs[0].request.thread_id as string;
  await expect.poll(() => page.url()).toContain(`thread=${threadId}`);

  await page.reload();
  await expect(page.locator(".codex-header__title strong")).toHaveText("只规划：训练 2 轮漏水检测方案");
  await expect(page.getByText("已校验训练方案")).toBeVisible();

  await page.goto("/#/agent-run");
  await page.goBack();
  await expect.poll(() => page.url()).toContain(`thread=${threadId}`);
  await expect(page.getByText("已校验训练方案")).toBeVisible();

  await page.getByRole("button", { name: "新建对话" }).click();
  await expect(page.getByRole("heading", { name: "今天想让 Agent 做什么？" })).toBeVisible();
  await expect.poll(() => page.url()).not.toContain("thread=");
  await page.reload();
  await expect(page.getByRole("heading", { name: "今天想让 Agent 做什么？" })).toBeVisible();
});

test("chat conversation delete button removes the thread and returns to a fresh chat", async ({ page }) => {
  const now = new Date().toISOString();
  const makeRun = (runId: string, threadId: string, objective: string) => ({
    run_id: runId,
    status: "planned",
    request: {
      task: "water_leak", campaign_id: `campaign_${runId}`, thread_id: threadId,
      objective, mode: "plan", use_llm_planner: false,
      constraints: { max_epochs: 2, max_batch: 8, device: "auto", seed: 0 },
    },
    plan: {
      task: "water_leak", objective, planner: "agent", planner_rationale: "删除测试方案",
      dataset: { dataset_id: "ds_chat_train", score: 1, reasons: [], rejected_candidates: [] },
      hyper_params: { base_weights: "yolov8n.pt", epochs: 2, batch: 8 }, safeguards: [],
    },
    tool_calls: [],
    created_at: now, updated_at: now,
  });
  // Runs intentionally stay after deletion: historical runs must not resurrect the thread in the UI.
  const runs = [
    makeRun("train_agent_del_keep", "thread_del_keep", "保留的对话"),
    makeRun("train_agent_del_remove", "thread_del_remove", "待删除的对话"),
  ];
  const deletedThreadIds: string[] = [];
  const threadShell = (run: (typeof runs)[number]) => ({
    thread_id: run.request.thread_id,
    title: run.request.objective,
    task: "water_leak",
    created_at: now,
    updated_at: now,
    last_run_id: run.run_id,
    last_status: run.status,
    run_ids: [run.run_id],
    run_count: 1,
    message_count: 2,
    summary: "",
    summarized_message_count: 0,
  });
  const detailFor = (threadId: string) => {
    const threadRuns = runs.filter((run) => run.request.thread_id === threadId);
    return {
      thread: threadRuns[0] ? threadShell(threadRuns[0]) : null,
      messages: [],
      runs: threadRuns,
    };
  };
  await page.route("**/api/datasets", (route) => route.fulfill({ json: [
    { dataset_id: "ds_chat_train", task: "water_leak", purpose: "training", evaluation_role: "none", sample_count: 120, blind: false, is_holdout_locked: false },
  ] }));
  await page.route("**/api/training-agent/decision-space", (route) => route.fulfill({ json: {
    version: "1", parameters: { epochs: { minimum: 1, maximum: 20 }, batch: { minimum: 1, maximum: 16 } }, safeguards: [],
  } }));
  await page.route("**/api/training-agent/runs?limit=100", (route) => route.fulfill({ json: runs }));
  await page.route("**/api/training-agent/threads?limit=100", (route) => route.fulfill({
    json: runs.filter((run) => !deletedThreadIds.includes(run.request.thread_id)).map(threadShell),
  }));
  await page.route("**/api/training-agent/threads/*", (route) => {
    const threadId = decodeURIComponent(new URL(route.request().url()).pathname.split("/").pop() ?? "");
    if (route.request().method() === "DELETE") {
      deletedThreadIds.push(threadId);
      return route.fulfill({ status: 204, body: "" });
    }
    if (deletedThreadIds.includes(threadId)) {
      return route.fulfill({ status: 404, json: { detail: "training agent thread not found" } });
    }
    return route.fulfill({ json: detailFor(threadId) });
  });

  const dialogs: string[] = [];
  page.on("dialog", async (dialog) => {
    dialogs.push(dialog.message());
    await dialog.accept();
  });

  await page.goto("/#/chat?thread=thread_del_keep");
  await expect(page.locator(".codex-header__title strong")).toHaveText("保留的对话");
  await expect(page.locator(".codex-thread-row")).toHaveCount(2);

  // Deleting a non-active conversation keeps the current thread open.
  const removeRow = page.locator(".codex-thread-row", { hasText: "待删除的对话" });
  await removeRow.getByRole("button", { name: "删除对话：待删除的对话" }).click();
  await expect.poll(() => deletedThreadIds).toEqual(["thread_del_remove"]);
  await expect(page.locator(".codex-thread-row", { hasText: "待删除的对话" })).toHaveCount(0);
  await expect(page.locator(".codex-header__title strong")).toHaveText("保留的对话");
  await expect(page).toHaveURL(/#\/chat\?thread=thread_del_keep$/);

  // Deleting the active conversation returns to a fresh chat and clears ?thread=.
  const keepRow = page.locator(".codex-thread-row", { hasText: "保留的对话" });
  await keepRow.getByRole("button", { name: "删除对话：保留的对话" }).click();
  await expect.poll(() => deletedThreadIds).toEqual(["thread_del_remove", "thread_del_keep"]);
  await expect(page.getByRole("heading", { name: "今天想让 Agent 做什么？" })).toBeVisible();
  await expect.poll(() => page.url()).not.toContain("thread=");
  await expect(page.locator(".codex-thread-row")).toHaveCount(0);
  expect(dialogs).toHaveLength(2);
  expect(dialogs[0]).toContain("待删除的对话");

  // Reopening a deleted thread URL must not rebuild the transcript from historical runs.
  await page.goto("/#/chat?thread=thread_del_remove");
  await expect(page.getByRole("heading", { name: "今天想让 Agent 做什么？" })).toBeVisible();
  await expect.poll(() => page.url()).not.toContain("thread=");
});
