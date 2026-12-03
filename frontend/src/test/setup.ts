// Adds DOM matchers such as toBeInTheDocument() to Vitest's expect.
import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

// Tests import describe/it/expect explicitly (no Vitest globals), so Testing
// Library cannot register its automatic cleanup; unmount after each test here.
afterEach(() => {
  cleanup();
});
