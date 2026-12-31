import { defineConfig, devices } from "@playwright/test";
import { DEAD_TARGET, SHARED, serveBuild } from "./e2e/support/settings.ts";

const PORT = 4273;

/** Tests that only matter with a touch screen. The other projects skip them. */
const TOUCH = /@touch/;

// The deterministic suite: the production build in real browsers, with the
// test answering every API request. No backend is involved.
export default defineConfig({
  ...SHARED,
  testDir: "./e2e",
  testIgnore: "**/integration/**",
  outputDir: "./test-results/e2e",
  globalTimeout: 10 * 60_000,
  use: { ...SHARED.use, baseURL: `http://127.0.0.1:${String(PORT)}` },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
      grepInvert: TOUCH,
    },
    {
      name: "firefox",
      use: { ...devices["Desktop Firefox"] },
      grepInvert: TOUCH,
    },
    // Playwright's own build of WebKit. It is related to Safari but is not it.
    {
      name: "webkit",
      use: { ...devices["Desktop Safari"] },
      grepInvert: TOUCH,
    },
    // Desktop browsers imitating a phone's screen and touch. Not real phones.
    {
      name: "touch-chromium",
      use: { ...devices["Pixel 7"] },
      grep: TOUCH,
    },
    {
      name: "touch-webkit",
      use: { ...devices["iPhone 15"] },
      grep: TOUCH,
    },
  ],
  webServer: serveBuild(PORT, DEAD_TARGET),
});
