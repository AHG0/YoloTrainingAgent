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
