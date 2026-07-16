import { defineConfig, devices } from "@playwright/test";
import { existsSync } from "node:fs";

const productTestPort = Number(process.env.PLAYWRIGHT_PORT ?? 5199);
const productTestBaseUrl = `http://127.0.0.1:${productTestPort}`;
const localChrome = "C:/Program Files/Google/Chrome/Application/chrome.exe";
const chromiumExecutable = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
  ?? (process.platform === "win32" && existsSync(localChrome) ? localChrome : undefined);

export default defineConfig({
  testDir: "./tests",
  fullyParallel: true,
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 1 : 0,
  // Vite compiles lazy page chunks on demand. Two workers keep this smoke
  // suite deterministic on developer laptops and small CI runners.
  workers: 2,
  reporter: process.env.CI ? [["html", { open: "never" }], ["github"]] : "list",
  use: {
    baseURL: productTestBaseUrl,
    launchOptions: chromiumExecutable ? { executablePath: chromiumExecutable } : undefined,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    { name: "desktop-chromium", use: { ...devices["Desktop Chrome"] } },
    { name: "mobile-chromium", use: { ...devices["Pixel 7"] } },
  ],
  webServer: {
    command: `npm run dev -- --port ${productTestPort} --strictPort`,
    url: productTestBaseUrl,
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
});
