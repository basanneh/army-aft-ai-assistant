import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { loadEnv } from "vite";
import { defineConfig } from "vitest/config";

// Vite (dev server and build) and Vitest (tests) share this configuration.
export default defineConfig(({ mode }) => {
  // Read here only. Without the VITE_ prefix it never reaches the browser.
  const { AFT_API_PROXY_TARGET: apiTarget } = loadEnv(
    mode,
    import.meta.dirname,
    "AFT_API_PROXY_TARGET",
  );
  return {
    plugins: [react(), tailwindcss()],
    server: {
      // The browser sees one origin, so the API needs no CORS. `npm run
      // preview` uses this too; production needs its own routing (README).
      proxy: { "/api/": apiTarget ?? "http://127.0.0.1:8000" },
    },
    build: {
      // Writes the licenses of all bundled dependencies (React, React DOM, ...)
      // to dist/.vite/license.md. Minification strips their in-file notices, so
      // this file must be deployed with the bundle.
      license: true,
    },
    test: {
      environment: "jsdom",
      setupFiles: ["./src/test/setup.ts"],
      restoreMocks: true,
    },
  };
});
