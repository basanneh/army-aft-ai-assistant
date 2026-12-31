import { expect, test as base } from "@playwright/test";
import { FakeApi } from "./api.ts";
import { Assistant } from "./assistant.ts";

export { expect };

interface Fixtures {
  /** Answers the page's questions. Always active. */
  api: FakeApi;
  assistant: Assistant;
}

export const test = base.extend<Fixtures>({
  api: [
    async ({ page, baseURL }, use) => {
      if (baseURL === undefined) throw new Error("No baseURL");
      const errors: string[] = [];
      page.on("pageerror", (error) => errors.push(error.message));
      const api = new FakeApi();
      await api.install(page, new URL(baseURL).origin);

      await use(api);

      expect(api.takeBlocked(), "requests nobody planned").toEqual([]);
      expect(errors, "uncaught errors in the page").toEqual([]);
      // Requests that are still held must not outlive the test.
      await page.context().unrouteAll({ behavior: "ignoreErrors" });
    },
    { auto: true },
  ],
  assistant: async ({ page }, use) => {
    await use(new Assistant(page));
  },
});
