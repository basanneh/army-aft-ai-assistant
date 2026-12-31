import type { AskResponse, ErrorCode } from "../src/api/types.ts";
import {
  CONTEXT_BUDGET_EXHAUSTED,
  EMPTY_OUTPUT,
  generated,
  INCOMPLETE,
  INSUFFICIENT_EVIDENCE,
  SERVER_TEXT,
} from "./support/responses.ts";
import { expect, test } from "./support/test.ts";

const REPLY = generated("Placeholder reply [Source 1].");

interface Shown {
  response: AskResponse;
  text: string;
  status: string;
  retry: boolean;
}

const OUTCOMES: Record<string, Shown> = {
  generated: {
    response: REPLY,
    text: "Placeholder reply [Source 1].",
    status: "Reply received.",
    retry: false,
  },
  incomplete: {
    response: INCOMPLETE,
    text: "This reply stopped before it was finished.",
    status: "Incomplete reply received.",
    retry: false,
  },
  "incomplete, without text": {
    response: { ...INCOMPLETE, answer: " " },
    text: "The language model did not produce an answer.",
    status: "No answer was produced. You can try again.",
    retry: true,
  },
  empty_output: {
    response: EMPTY_OUTPUT,
    text: "The language model did not produce an answer.",
    status: "No answer was produced. You can try again.",
    retry: true,
  },
  insufficient_evidence: {
    response: INSUFFICIENT_EVIDENCE,
    text: "That does not mean ATP 7-22.02 has no answer.",
    status: "The search returned no passages.",
    retry: false,
  },
  context_budget_exhausted: {
    response: CONTEXT_BUDGET_EXHAUSTED,
    text: "This is a problem with the assistant, not with your question",
    status: "A server limit prevented an answer.",
    retry: false,
  },
};

for (const [name, { response, text, status, retry }] of Object.entries(
  OUTCOMES,
)) {
  test(`rag_status ${name}`, async ({ api, assistant }) => {
    await assistant.open();
    api.reply(response);
    await assistant.send("Question");
    await expect(assistant.reply().root).toContainText(text);
    await expect(assistant.status).toHaveText(status);
    await expect(assistant.reply().retry).toHaveCount(retry ? 1 : 0);
    // Names from the API are not words for users.
    await expect(assistant.reply().root).not.toContainText(response.rag_status);
  });
}

const ERRORS: [ErrorCode, string][] = [
  ["server_misconfigured", "has a problem and could not answer"],
  ["internal_error", "has a problem and could not answer"],
  ["provider_error", "returned a response that cannot be used"],
  ["server_busy", "busy with other questions"],
  ["retrieval_unavailable", "cannot be searched right now"],
  ["provider_unavailable", "is not available right now"],
  ["provider_timeout", "took too long to answer"],
  ["not_found", "has a problem and could not answer"],
];

for (const [code, text] of ERRORS) {
  test(`error ${code}`, async ({ page, api, assistant }) => {
    await assistant.open();
    api.hold().fail(code);
    await assistant.send("Question");
    await expect(assistant.reply().root).toContainText(text);
    await expect(assistant.status).toHaveText(
      "The request failed. You can try again.",
    );
    await expect(assistant.reply().retry).toBeVisible();
    await expect(page.locator("body")).not.toContainText(SERVER_TEXT);
    await expect(page.locator("body")).not.toContainText(code);
  });
}

test.describe("failures that are not the API's own", () => {
  test("no connection", async ({ api, assistant }) => {
    await assistant.open();
    api.hold().disconnect();
    await assistant.send("Question");
    await expect(assistant.reply().root).toContainText("could not be reached");
  });

  test("a proxy's error page", async ({ api, assistant }) => {
    await assistant.open();
    api.hold().raw(502, `<h1>${SERVER_TEXT}</h1>`);
    await assistant.send("Question");
    await expect(assistant.reply().root).toContainText("could not be reached");
    await expect(assistant.reply().root).not.toContainText(SERVER_TEXT);
  });

  test("a page instead of JSON, and JSON that breaks the contract", async ({
    api,
    assistant,
  }) => {
    await assistant.open();
    api.hold().raw(200, "<!doctype html>");
    await assistant.send("First");
    await expect(assistant.reply().root).toContainText("cannot be read");
    api
      .hold()
      .raw(200, JSON.stringify({ ...REPLY, rag_status: "new" }), "text/json");
    await assistant.send("Second");
    await expect(assistant.reply(1).root).toContainText("cannot be read");
    await expect(assistant.reply(1).root).not.toContainText("Placeholder");
  });

  test("no response within 60 seconds", async ({ page, api, assistant }) => {
    // Playwright's clock: the test does not wait a minute.
    await page.clock.install();
    await assistant.open();
    const held = api.hold();
    await assistant.send("Question");
    await expect(assistant.messages).toHaveCount(2);
    await page.clock.runFor(59_000);
    await expect(assistant.status).toHaveText("Waiting for a reply…");
    await page.clock.runFor(1_500);
    await expect(assistant.reply().root).toContainText(
      "took too long to respond",
    );
    // Too late: it must not replace the failure.
    held.reply(REPLY);
    await page.clock.runFor(1_000);
    await expect(assistant.reply().root).not.toContainText("Placeholder");
  });
});

test("nothing is retried without the user", async ({
  page,
  api,
  assistant,
}) => {
  await page.clock.install();
  await assistant.open();
  api.hold().fail("server_busy");
  await assistant.send("Question");
  await expect(assistant.reply().retry).toBeVisible();
  await page.clock.runFor(10 * 60_000);
  await assistant.goTo("About");
  await assistant.goTo("Assistant");
  await expect(assistant.reply().retry).toBeVisible();
  expect(api.requests).toHaveLength(1);
});

test("Try again asks the same question once, in its place", async ({
  api,
  assistant,
}) => {
  await assistant.open();
  api.hold().fail("provider_unavailable");
  await assistant.send("Failing question");
  await expect(assistant.reply().retry).toBeVisible();
  api.reply(generated("Another reply."));
  await assistant.send("Another question");
  await expect(assistant.reply(1).root).toContainText("Another reply.");

  const held = api.hold();
  await assistant.reply().retry.click();
  await expect(assistant.reply().root).toContainText("Waiting for a reply…");
  // The button is gone, so focus must not be lost with it.
  await expect(assistant.conversation).toBeFocused();
  // It can fail again, and be tried again.
  held.fail("provider_timeout");
  await expect(assistant.reply().root).toContainText("took too long to answer");
  api.reply(REPLY);
  await assistant.reply().retry.press("Enter");
  await expect(assistant.reply().root).toContainText("Placeholder reply");

  await expect(assistant.messages).toHaveCount(4);
  await expect(assistant.reply(1).root).toContainText("Another reply.");
  expect(api.questions).toEqual([
    "Failing question",
    "Another question",
    "Failing question",
    "Failing question",
  ]);
});

test("Try again is blocked while another request is pending", async ({
  api,
  assistant,
}) => {
  await assistant.open();
  api.hold().fail("server_busy");
  await assistant.send("First");
  await expect(assistant.reply().retry).toBeVisible();
  const held = api.hold();
  await assistant.send("Second");
  await expect(assistant.reply().retry).toHaveAttribute(
    "aria-disabled",
    "true",
  );
  await assistant.reply().retry.click({ force: true });
  held.reply(REPLY);
  await expect(assistant.reply(1).root).toContainText("Placeholder reply");
  expect(api.questions).toEqual(["First", "Second"]);
});
