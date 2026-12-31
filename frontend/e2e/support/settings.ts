import type { PlaywrightTestConfig } from "@playwright/test";

/**
 * Where `/api/` goes when no API belongs to a test run. Nothing listens there:
 * port 9 needs administrator rights. The preview server's normal default is a
 * developer's own backend, which would call the paid Claude API.
 */
export const DEAD_TARGET = "http://127.0.0.1:9";

// Playwright stops its servers after Ctrl+C (SIGINT), but SIGTERM, which CI
// systems and `timeout` send, would leave them running. Workers load this too,
// but only the main process owns the servers.
if (process.env.TEST_WORKER_INDEX === undefined) {
  process.once("SIGTERM", () => {
    process.kill(process.pid, "SIGINT");
  });
}

/**
 * Builds the production bundle and serves it.
 *
 * It always starts its own server. If the port is taken, the run stops instead
 * of testing whatever happens to be there.
 */
export function serveBuild(port: number, apiTarget: string) {
  return {
    name: "page",
    command: `npm run build && npm run preview -- --host 127.0.0.1 --port ${String(port)} --strictPort`,
    url: `http://127.0.0.1:${String(port)}/`,
    reuseExistingServer: false,
    timeout: 90_000,
    stdout: "ignore",
    stderr: "pipe",
    // Wins over any .env file.
    env: { AFT_API_PROXY_TARGET: apiTarget },
    gracefulShutdown: { signal: "SIGTERM", timeout: 5_000 },
  } as const;
}

export const SHARED = {
  testMatch: "**/*.e2e.ts",
  fullyParallel: true,
  // A test that fails sometimes is a finding. Repeating it would hide that.
  retries: 0,
  // A forgotten `test.only` would silently skip everything else.
  forbidOnly: true,
  timeout: 30_000,
  expect: { timeout: 5_000 },
  reporter: [["list"], ["html", { open: "never" }]],
  use: {
    actionTimeout: 5_000,
    navigationTimeout: 15_000,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    // Service workers could answer requests without the tests seeing them.
    serviceWorkers: "block",
    // Everything but this computer goes to a proxy that does not exist, so
    // even a request that the tests failed to intercept cannot leave it.
    proxy: { server: DEAD_TARGET, bypass: "127.0.0.1" },
  },
} satisfies PlaywrightTestConfig;
