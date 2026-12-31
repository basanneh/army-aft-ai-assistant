import { expect, type Page, test as base } from "@playwright/test";
import { parseAskResponse } from "../../src/api/parse.ts";
import type { AskResponse } from "../../src/api/types.ts";
import { Assistant } from "../support/assistant.ts";

// The page, the API, the database and retrieval are real. The language model is
// always a mock (backend/tests/e2e_server.py). Two cases are forced there: a
// search without results, and no room for any passage.

const test = base.extend<{ assistant: Assistant }>({
  assistant: async ({ page, baseURL }, use) => {
    const outside: string[] = [];
    page.on("request", (request) => {
      if (new URL(request.url()).origin !== baseURL)
        outside.push(request.url());
    });
    const assistant = new Assistant(page);
    await assistant.open();
    await use(assistant);
    expect(outside, "requests to other servers").toEqual([]);
  },
});

/** Sends a question and returns the API's own response. */
async function ask(
  page: Page,
  assistant: Assistant,
  question: string,
): Promise<AskResponse> {
  const answered = page.waitForResponse("**/api/v1/ask");
  await assistant.send(question);
  const response = await answered;
  expect(response.status()).toBe(200);
  const body = parseAskResponse(await response.json());
  // Null if the model was not asked at all. Never a paid one.
  expect([null, "mock"]).toContain(body.provider);
  return body;
}

test("a real search: its passages are shown as the API describes them", async ({
  page,
  assistant,
}) => {
  const body = await ask(
    page,
    assistant,
    "How many exercises are in Conditioning Drill 2?",
  );
  expect(body).toMatchObject({
    rag_status: "generated",
    citation_status: "resolved",
    provider: "mock",
  });
  const reply = assistant.reply();
  await expect(reply.root).toContainText("Demonstration, not Army guidance");
  await expect(reply.root).toContainText(body.answer);
  expect(body.citations).toHaveLength(2);
  for (const citation of body.citations) {
    const source = reply.source(citation.source_id);
    await expect(source).toContainText("ATP 7-22.02");
    for (const page of citation.pages) {
      await expect(source).toContainText(`PDF page ${String(page)}`);
    }
    await reply.details(citation.source_id).click();
    await expect(source).toContainText(citation.chunk.chunk_id);
  }
  await reply.reference(1, 1).click();
  await expect(reply.source(1)).toBeFocused();
  await reply.back(1).click();
  await expect(reply.reference(1, 1)).toBeFocused();
});

const OUTCOMES = [
  [
    "e2e: invalid",
    "generated",
    "invalid_references",
    "Source 99 was not among",
  ],
  [
    "e2e: no references",
    "generated",
    "missing_references",
    "does not reference any source",
  ],
  ["e2e: incomplete", "incomplete", "not_applicable", "stopped before"],
  ["e2e: empty", "empty_output", "not_applicable", "did not produce an answer"],
  [
    "e2e: no passages",
    "insufficient_evidence",
    "not_applicable",
    "returned no passages",
  ],
  [
    "e2e: no room",
    "context_budget_exhausted",
    "not_applicable",
    "a size limit on the server",
  ],
] as const;

for (const [question, ragStatus, citationStatus, text] of OUTCOMES) {
  test(`${ragStatus}, ${citationStatus}`, async ({ page, assistant }) => {
    const body = await ask(page, assistant, question);
    expect(body.rag_status).toBe(ragStatus);
    expect(body.citation_status).toBe(citationStatus);
    await expect(assistant.reply().root).toContainText(text);
  });
}

const ERRORS = [
  ["e2e: timeout", 504, "took too long to answer"],
  ["e2e: unavailable", 503, "is not available right now"],
  ["e2e: unusable", 502, "returned a response that cannot be used"],
] as const;

for (const [question, status, text] of ERRORS) {
  test(`model error, HTTP ${String(status)}`, async ({ page, assistant }) => {
    const answered = page.waitForResponse("**/api/v1/ask");
    await assistant.send(question);
    expect((await answered).status()).toBe(status);
    await expect(assistant.reply().root).toContainText(text);
    await expect(assistant.reply().retry).toBeVisible();
    await expect(page.locator("body")).not.toContainText("Internal text");
  });
}

test("a question too long for the embedding model comes back", async ({
  page,
  assistant,
}) => {
  // Within the limit of characters. Only the server can count its tokens.
  const question = "中".repeat(1000);
  const answered = page.waitForResponse("**/api/v1/ask");
  await assistant.send(question);
  expect((await answered).status()).toBe(422);
  await expect(assistant.reply().root).toContainText("too long to search with");
  await expect(assistant.question).toHaveValue(question);
});
