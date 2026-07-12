const { chromium } = require("../frontend/node_modules/@playwright/test");

(async () => {
  const browser = await chromium.launch({ headless: true, channel: "msedge" });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on("console", (msg) => { if (msg.type() === "error") errors.push(msg.text()); });
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("http://127.0.0.1:5178", { waitUntil: "networkidle" });
  await page.evaluate(() => localStorage.setItem("gdsagent.page", "training-agent"));
  await page.reload({ waitUntil: "networkidle" });

  const view = page.getByRole("button", { name: "查看" }).first();
  await view.waitFor({ state: "visible" });
  await view.click();
  const historyModalVisible = await page.getByText("大模型训练规划", { exact: true }).isVisible();
  await page.getByRole("button", { name: "Close" }).click();

  await page.getByRole("button", { name: "运行 Training Agent" }).click();
  const liveHeading = page.getByText("模型实时输出", { exact: true });
  await liveHeading.waitFor({ state: "visible", timeout: 5000 });
  const output = liveHeading.locator("xpath=following-sibling::pre");
  const initialText = await output.textContent();
  await page.waitForFunction(() => {
    const blocks = [...document.querySelectorAll("pre")];
    return blocks.some((node) => (node.textContent || "").length > 30 && node.textContent !== "等待模型输出...");
  }, null, { timeout: 90000 });
  const streamedText = await output.textContent();
  await page.getByText("最终采用方案", { exact: true }).waitFor({ state: "visible", timeout: 120000 });
  await page.screenshot({ path: "artifacts/training-agent-desktop.png", fullPage: true });

  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForTimeout(500);
  const overflow = await page.evaluate(() => ({
    body: document.body.scrollWidth - document.body.clientWidth,
    modal: (() => {
      const el = document.querySelector(".ant-modal");
      return el ? el.scrollWidth - el.clientWidth : 0;
    })(),
  }));
  await page.screenshot({ path: "artifacts/training-agent-mobile.png", fullPage: true });

  console.log(JSON.stringify({
    historyModalVisible,
    initialLength: initialText?.length || 0,
    streamedLength: streamedText?.length || 0,
    overflow,
    errors,
  }, null, 2));
  await browser.close();
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
