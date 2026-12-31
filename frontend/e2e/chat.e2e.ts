import { generated } from "./support/responses.ts";
import { expect, test } from "./support/test.ts";

const REPLY = generated("Placeholder reply [Source 1].");

test("a question is sent with Enter, waits, and gets its reply", async ({
  api,
  assistant,
}) => {
  await assistant.open();
  const held = api.hold();
  await assistant.send("How does this work?");

  await expect(assistant.messages).toHaveCount(2);
  await expect(assistant.messages.first()).toContainText("How does this work?");
  await expect(assistant.reply().root).toContainText("Waiting for a reply…");
  await expect(assistant.status).toHaveText("Waiting for a reply…");
  await expect(assistant.question).toHaveValue("");
  await expect(assistant.question).toBeFocused();
  await expect(assistant.ask).toHaveAttribute("aria-disabled", "true");

  held.reply(REPLY);
  await expect(assistant.reply().root).toContainText("Placeholder reply");
  await expect(assistant.reply().root).not.toContainText("Waiting");
  await expect(assistant.status).toHaveText("Reply received.");
  await expect(assistant.ask).toHaveAttribute("aria-disabled", "false");
  await expect(assistant.question).toBeFocused();
  expect(api.questions).toEqual(["How does this work?"]);
});

test("the request has the question alone, and no credentials", async ({
  page,
  baseURL,
  api,
  assistant,
}) => {
  await page
    .context()
    .addCookies([{ name: "session", value: "synthetic", url: baseURL }]);
  await assistant.open();
  api.reply(REPLY);
  await assistant.send("First");
  await expect(assistant.reply().root).toContainText("Placeholder reply");
  api.reply(REPLY);
  await assistant.question.fill("Second");
  await assistant.ask.click();
  await expect(assistant.reply(1).root).toContainText("Placeholder reply");

  expect(
    api.requests.map((request) => request.postDataJSON() as unknown),
  ).toEqual([{ question: "First" }, { question: "Second" }]);
  for (const request of api.requests) {
    const headers = await request.allHeaders();
    expect(headers.cookie).toBeUndefined();
    expect(headers.authorization).toBeUndefined();
    expect(headers["x-api-key"]).toBeUndefined();
  }
});

test("Shift+Enter adds a line", async ({ api, assistant }) => {
  await assistant.open();
  await assistant.question.fill("One");
  await assistant.question.press("Shift+Enter");
  await assistant.question.pressSequentially("Two");
  await expect(assistant.question).toHaveValue("One\nTwo");
  api.reply(REPLY);
  await assistant.question.press("Enter");
  await expect(assistant.reply().root).toContainText("Placeholder reply");
  expect(api.questions).toEqual(["One\nTwo"]);
});

test.describe("validation, before anything is sent", () => {
  test("an empty question is a mistake only once sent", async ({
    api,
    assistant,
  }) => {
    await assistant.open();
    await assistant.question.fill("  \n ");
    await expect(assistant.problem).toBeHidden();
    await assistant.question.press("Enter");
    await expect(assistant.problem).toHaveText("Enter a question.");
    await expect(assistant.question).toHaveAttribute("aria-invalid", "true");
    await expect(assistant.question).toHaveAccessibleDescription(
      /^Enter a question\./,
    );
    await assistant.question.fill("Now there is one");
    await expect(assistant.problem).toBeHidden();
    expect(api.requests).toHaveLength(0);
  });

  test("a question can have 1,000 characters, counted as the API does", async ({
    page,
    api,
    assistant,
  }) => {
    await assistant.open();
    // Each emoji is two units in JavaScript and one character for the API.
    await assistant.question.fill("😀".repeat(1001));
    await expect(assistant.problem).toHaveText(
      "Shorten your question to 1,000 characters or fewer.",
    );
    await expect(page.getByText("1,001 / 1,000")).toBeVisible();
    await assistant.question.press("Enter");
    await expect(assistant.messages).toHaveCount(0);
    expect(api.requests).toHaveLength(0);

    api.reply(REPLY);
    await assistant.send("😀".repeat(1000));
    await expect(assistant.reply().root).toContainText("Placeholder reply");
    expect(api.questions).toEqual(["😀".repeat(1000)]);
  });
});

test("one request at a time: nothing is sent while waiting", async ({
  api,
  assistant,
}) => {
  await assistant.open();
  const held = api.hold();
  await assistant.send("First");
  await expect(assistant.messages).toHaveCount(2);

  await assistant.send("Second");
  // Playwright would wait for the button to be enabled. Users do not.
  await assistant.ask.click({ force: true });
  await expect(assistant.question).toHaveValue("Second");
  await expect(assistant.messages).toHaveCount(2);

  held.reply(REPLY);
  await expect(assistant.reply().root).toContainText("Placeholder reply");
  // The draft is kept, and is still not sent by itself.
  await expect(assistant.question).toHaveValue("Second");
  expect(api.questions).toEqual(["First"]);
});

test.describe("a question that the API rejects", () => {
  test("returns to the question box to be corrected", async ({
    api,
    assistant,
  }) => {
    await assistant.open();
    const held = api.hold();
    await assistant.send("Too long to search");
    // White space alone is not a draft worth keeping.
    await assistant.question.fill("   ");
    held.fail("invalid_request", [{ field: "question", code: "too_long" }]);

    const reply = assistant.reply();
    await expect(reply.root).toContainText("too long to search with");
    await expect(reply.retry).toHaveCount(0);
    await expect(assistant.question).toHaveValue("Too long to search");
    expect(api.requests).toHaveLength(1);

    api.reply(REPLY);
    await assistant.send("Shorter");
    await expect(assistant.reply(1).root).toContainText("Placeholder reply");
    expect(api.questions).toEqual(["Too long to search", "Shorter"]);
  });

  test("does not replace a draft already begun", async ({ api, assistant }) => {
    await assistant.open();
    const held = api.hold();
    await assistant.send("Rejected");
    await assistant.question.fill("Next question");
    held.fail("invalid_request", [
      { field: "question", code: "invalid_characters" },
    ]);
    await expect(assistant.reply().root).toContainText(
      "characters that cannot be used",
    );
    await expect(assistant.question).toHaveValue("Next question");
  });
});

// There is no Cancel button. Only leaving the page cancels a request.
test("reloading cancels the request and clears the conversation", async ({
  page,
  api,
  assistant,
}) => {
  await assistant.open();
  const held = api.hold();
  await assistant.send("Abandoned");
  await expect(assistant.messages).toHaveCount(2);
  const cancelled = page.waitForEvent("requestfailed", (request) =>
    request.url().endsWith("/api/v1/ask"),
  );
  await page.reload();
  await cancelled;
  await expect(assistant.messages).toHaveCount(0);

  // The reply arrives for a page that no longer exists.
  held.reply(REPLY);
  api.reply(generated("Reply to the new question."));
  await assistant.send("New question");
  await expect(assistant.reply().root).toContainText("the new question");
  await expect(assistant.messages).toHaveCount(2);
  expect(api.questions).toEqual(["Abandoned", "New question"]);
});

test("a request, the messages and the draft survive a visit to About", async ({
  api,
  assistant,
}) => {
  await assistant.open();
  const held = api.hold();
  await assistant.send("Question");
  await assistant.question.fill("Draft");
  await assistant.goTo("About");
  await expect(assistant.status).toHaveText("Waiting for a reply…");
  held.reply(REPLY);
  await expect(assistant.status).toHaveText("Reply received.");

  await assistant.goTo("Assistant");
  await expect(assistant.reply().root).toContainText("Placeholder reply");
  await expect(assistant.question).toHaveValue("Draft");
  expect(api.requests).toHaveLength(1);
});
