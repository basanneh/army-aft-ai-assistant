import type { Locator } from "@playwright/test";
import type { Assistant } from "./support/assistant.ts";
import { focusOutline, isInView, topOf } from "./support/page.ts";
import { generated, INCOMPLETE } from "./support/responses.ts";
import { expect, test } from "./support/test.ts";

/** Source 1 three times and source 2 once. The emoji shifts string indexes. */
const REPEATED =
  "Placeholder 😀 [Source 1]. Then [Source 2] and [Source 1]. Last [Source 1].";
const CAVEAT =
  "A reference does not show that a passage supports the statement, or that the statement is correct.";

/** Whether an outline marks the element clearly: WCAG asks for 3:1. */
async function expectOutlined(element: Locator) {
  const outline = await focusOutline(element);
  expect(outline.style).toBe("solid");
  expect(outline.width).toBeGreaterThanOrEqual(2);
  expect(outline.contrast).toBeGreaterThanOrEqual(3);
}

/** How far the conversation is from its end. */
function toEnd(assistant: Assistant): Promise<number> {
  return assistant.conversation.evaluate((area) =>
    Math.round(area.scrollHeight - area.clientHeight - area.scrollTop),
  );
}

test.describe("citation_status", () => {
  test("resolved: every reference opens its source", async ({
    api,
    assistant,
  }) => {
    await assistant.open();
    api.reply(generated(REPEATED));
    await assistant.send("Question");
    const reply = assistant.reply();
    await expect(reply.root).toContainText(REPEATED);
    await expect(reply.root).toContainText(CAVEAT);
    await expect(
      reply.root
        .getByRole("list", { name: "Sources for this reply" })
        .getByRole("listitem"),
    ).toHaveCount(2);
    await expect(reply.source(1)).toContainText("Referenced 3 times");
    await expect(reply.source(1)).toContainText(
      "Printed page 5-9 (PDF page 91)",
    );
    await expect(reply.source(2)).toContainText("Referenced once");
    await reply.reference(2).click();
    await expect(reply.source(2)).toBeFocused();
  });

  test("invalid_references: the valid ones work, the others are explained", async ({
    api,
    assistant,
  }) => {
    await assistant.open();
    api.reply(
      generated("Good [Source 1], unknown [Source 9], bad [Source 0]."),
    );
    await assistant.send("Question");
    const reply = assistant.reply();
    await expect(reply.root).toContainText(
      "Source 9 was not among the passages given to the AI model",
    );
    await expect(reply.root).toContainText(
      "One source reference in this reply could not be read.",
    );
    await expect(reply.root.getByRole("button", { name: /^\[/ })).toHaveText([
      "[Source 1]",
    ]);
    await reply.reference(1).click();
    await expect(reply.source(1)).toBeFocused();
  });

  test("missing_references: said plainly", async ({ api, assistant }) => {
    await assistant.open();
    api.reply(generated("Placeholder without references."));
    await assistant.send("Question");
    const { root } = assistant.reply();
    await expect(root).toContainText(
      "This reply does not reference any source.",
    );
    await expect(root).not.toContainText("Sources for this reply");
  });

  test("not_applicable: markers in partial text are not checked or opened", async ({
    api,
    assistant,
  }) => {
    await assistant.open();
    api.reply({ ...INCOMPLETE, answer: "Partial [Source 1] and" });
    await assistant.send("Question");
    const { root } = assistant.reply();
    await expect(root).toContainText("Partial [Source 1] and");
    await expect(root).toContainText(
      "any source references in it were not checked",
    );
    await expect(root.getByRole("button")).toHaveCount(0);
  });
});

test("missing metadata is stated, never filled in", async ({
  api,
  assistant,
}) => {
  await assistant.open();
  api.reply(
    generated("Placeholder [Source 1].", {
      metadata: {
        publication_number: null,
        publication_title: null,
        chapter: null,
        pages: [3],
        page_labels: [{ page_number: 3, label: "" }],
      },
    }),
  );
  await assistant.send("Question");
  const source = assistant.reply().source(1);
  await expect(source.getByText("Not recorded")).toHaveCount(2);
  await expect(source).toContainText(
    "PDF page 3 (no printed page number recorded)",
  );
  await assistant.reply().details(1).click();
  await expect(source).toContainText("Not compared with the PDF.");
});

test("markup in answers and metadata is shown as text", async ({
  page,
  api,
  assistant,
}) => {
  const html = `<img src="/x.png" onerror="document.title='run'"><b>bold</b>`;
  await assistant.open();
  api.reply(
    generated(`${html} [Source 1]`, { metadata: { publication_title: html } }),
  );
  await assistant.send(html);
  await expect(assistant.messages.first()).toContainText(html);
  await expect(assistant.reply().root).toContainText(html);
  await expect(assistant.reply().source(1)).toContainText(html);
  await expect(assistant.conversation.locator("img, b")).toHaveCount(0);
  await expect(page).toHaveTitle("Army Fitness AI Assistant");
});

for (const way of ["mouse", "keyboard"] as const) {
  const use = (element: Locator) =>
    way === "mouse" ? element.click() : element.press("Enter");

  test(`Back to answer returns to exactly the reference used, by ${way}`, async ({
    api,
    assistant,
  }) => {
    await assistant.open();
    api.reply(generated(REPEATED));
    await assistant.send("Question");
    const reply = assistant.reply();
    for (const index of [2, 0, 1]) {
      await use(reply.reference(1, index));
      await expect(reply.source(1)).toBeFocused();
      await expectOutlined(reply.source(1));
      await use(reply.back(1));
      await expect(reply.reference(1, index)).toBeFocused();
      await expectOutlined(reply.reference(1, index));
      expect(await isInView(reply.reference(1, index))).toBe(true);
    }
  });
}

test("the reference used last is remembered while About is shown", async ({
  page,
  api,
  assistant,
}) => {
  await assistant.open();
  for (const index of [0, 1]) {
    api.reply(generated(REPEATED));
    await assistant.send("Question");
    await expect(assistant.reply(index).source(2)).toBeAttached();
  }
  await assistant.reply(0).reference(1, 2).click();
  await assistant.reply(1).reference(1, 1).click();

  await assistant.goTo("About");
  // Without this, Back can undo the address before About is ever drawn.
  await expect(
    page.getByRole("region", { name: "About this assistant" }),
  ).toBeFocused();
  await page.goBack();
  await expect(assistant.conversation).toBeFocused();

  // Each reply has its own, and source 2 was never opened.
  await assistant.reply(0).back(1).click();
  await expect(assistant.reply(0).reference(1, 2)).toBeFocused();
  await assistant.reply(1).back(1).click();
  await expect(assistant.reply(1).reference(1, 1)).toBeFocused();
  await assistant.reply(1).back(2).click();
  await expect(assistant.reply(1).reference(2)).toBeFocused();
});

test("a reference opens the source of its own reply", async ({
  page,
  api,
  assistant,
}) => {
  await assistant.open();
  for (const index of [0, 1]) {
    api.reply(generated(REPEATED));
    await assistant.send("Question");
    await expect(assistant.reply(index).source(2)).toBeAttached();
  }
  await assistant.reply(0).reference(1).click();
  await expect(assistant.reply(0).source(1)).toBeFocused();
  await assistant.reply(1).reference(1).click();
  await expect(assistant.reply(1).source(1)).toBeFocused();
  await expect(page).toHaveURL(/#\/$/);
  expect(api.requests).toHaveLength(2);
});

test.describe("technical details, at the end of the conversation", () => {
  // Low enough that the reply does not fit, so that there is an end to be at.
  test.use({ viewport: { width: 1200, height: 640 } });

  test.beforeEach(async ({ api, assistant }) => {
    await assistant.open();
    api.reply(generated(REPEATED));
    await assistant.send("Question");
    await expect(assistant.reply().source(2)).toBeAttached();
    await assistant.conversation.evaluate((area) => {
      area.scrollTop = area.scrollHeight;
    });
    await expect.poll(() => toEnd(assistant)).toBeLessThanOrEqual(1);
  });

  test("opening and closing by click does not move the user", async ({
    assistant,
  }) => {
    const summary = assistant.reply().details(2);
    const passage = assistant.reply().source(2).getByText("passage-2");
    await expect(summary).toBeInViewport();
    const top = await topOf(summary);
    await summary.click();
    await expect(passage).toBeVisible();
    expect(await topOf(summary)).toBe(top);
    expect(await toEnd(assistant)).toBeGreaterThan(50);

    // Writing afterwards does not move it either.
    await assistant.question.fill("Draft\nof three\nlines");
    expect(await topOf(summary)).toBe(top);
    await assistant.question.fill("");
    await summary.click();
    await expect(passage).toBeHidden();
    await expect(summary).toBeInViewport();
  });

  // Find-in-page opens details without a click, too. That order of events
  // cannot be produced here: see "Find-in-page" in the README.
  test("opening them without a click does not move the user", async ({
    assistant,
  }) => {
    const summary = assistant.reply().details(2);
    const top = await topOf(summary);
    await summary.evaluate((element) => {
      const details = element.closest("details");
      if (details === null) throw new Error("No details");
      details.open = true;
    });
    await expect(
      assistant.reply().source(2).getByText("passage-2"),
    ).toBeVisible();
    // The observers run while the browser prepares the next frames.
    await assistant.page.evaluate(
      () =>
        new Promise((resolve) => {
          requestAnimationFrame(() => requestAnimationFrame(resolve));
        }),
    );
    expect(await topOf(summary)).toBe(top);
    expect(await toEnd(assistant)).toBeGreaterThan(50);
  });
});
