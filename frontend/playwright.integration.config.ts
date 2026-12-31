import { defineConfig, devices } from "@playwright/test";
import { SHARED, serveBuild } from "./e2e/support/settings.ts";

const PAGE_PORT = 4274;
const API_PORT = 8273;
const API = `http://127.0.0.1:${String(API_PORT)}`;

// Opt-in: the production build with the real API, database and retrieval, but
// always a mock language model. Needs the local database (see the README).
export default defineConfig({
  ...SHARED,
  testDir: "./e2e/integration",
  outputDir: "./test-results/integration",
  globalTimeout: 5 * 60_000,
  // One API worker with one embedding model.
  workers: 1,
  use: {
    ...SHARED.use,
    ...devices["Desktop Chrome"],
    baseURL: `http://127.0.0.1:${String(PAGE_PORT)}`,
  },
  projects: [{ name: "integration-chromium" }],
  webServer: [
    {
      name: "api",
      command: `"${process.env.AFT_E2E_PYTHON ?? ".venv/bin/python"}" tests/e2e_server.py ${String(API_PORT)}`,
      cwd: "../backend",
      // Answers only after the model and the collection have been checked.
      url: `${API}/openapi.json`,
      reuseExistingServer: false,
      timeout: 120_000,
      stdout: "ignore",
      stderr: "pipe",
      gracefulShutdown: { signal: "SIGTERM", timeout: 5_000 },
    },
    serveBuild(PAGE_PORT, API),
  ],
});
