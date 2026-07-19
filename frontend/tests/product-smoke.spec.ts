import { expect, test } from "@playwright/test";

const routes = ["dashboard", "agent-run", "experiments", "benchmarks", "trainer", "eval-report"] as const;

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
  await expect(navigation.getByRole("button")).toHaveCount(6);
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
