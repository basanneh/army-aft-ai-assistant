import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Vite (dev server and build) and Vitest (tests) share this configuration.
export default defineConfig({
  plugins: [react(), tailwindcss()],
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
});
