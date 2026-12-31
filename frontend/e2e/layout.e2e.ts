import {
  isInView,
  sidewaysOverflow,
  topOf,
  WINDOW_NAMES,
  WINDOWS,
} from "./support/page.ts";
import { generated } from "./support/responses.ts";
import { expect, test } from "./support/test.ts";

const LONG_WORD = "unbroken".repeat(30);
const PARAGRAPHS = Array.from(
  { length: 14 },
  (_, i) =>
    `Placeholder paragraph ${String(i + 1)}. ${"Filler words. ".repeat(20)}`,
).join("\n\n");

for (const name of WINDOW_NAMES) {
  test.describe(name, () => {
    test.use({ viewport: WINDOWS[name] });

    test("nothing scrolls sideways, whatever is shown", async ({
      page,
      api,
      assistant,
    }) => {
      await assistant.open();
      await expect(
        page.getByRole("heading", { name: /^Questions about Army drills/ }),
      ).toBeVisible();
      expect(await sidewaysOverflow(page), "empty").toEqual([]);

      api.reply(
        generated(`${LONG_WORD} [Source 1] [Source 2] [Source 9]`, {
          metadata: { publication_title: LONG_WORD },
        }),
      );
      await assistant.send(LONG_WORD);
      await expect(assistant.reply().source(2)).toBeVisible();
      await assistant.reply().details(1).click();
      expect(await sidewaysOverflow(page), "conversation").toEqual([]);

      await assistant.question.fill("a".repeat(1001));
      await expect(assistant.problem).toBeVisible();
      expect(await sidewaysOverflow(page), "error").toEqual([]);
    });

    test("the whole task can be done", async ({ api, assistant }) => {
      await assistant.open();
      await assistant.question.scrollIntoViewIfNeeded();
      await expect(assistant.question).toBeInViewport({ ratio: 1 });
      await expect(assistant.ask).toBeInViewport({ ratio: 1 });
      const held = api.hold();
      await assistant.question.fill("Question");
      await assistant.ask.click();
      await expect(assistant.messages).toHaveCount(2);
      // A question that fits with its placeholder is visible with it.
      expect(await isInView(assistant.messages.first())).toBe(true);
      held.reply(generated("Placeholder [Source 1]."));
      const reply = assistant.reply();
      await reply.reference(1).click();
      await expect(reply.source(1)).toBeFocused();
      await expect(reply.source(1)).toBeInViewport();
      await reply.back(1).click();
      await expect(reply.reference(1)).toBeFocused();
      expect(await isInView(reply.reference(1))).toBe(true);
    });

    test("a long reply shows from its start and typing does not move it", async ({
      api,
      assistant,
    }) => {
      await assistant.open();
      api.reply(generated(PARAGRAPHS));
      await assistant.send("Question");
      const { root } = assistant.reply();
      await expect(root).toContainText("Placeholder paragraph 14");
      const top = await topOf(root);
      expect(
        await isInView(
          root
            .getByText("Demonstration")
            .or(root.getByText("Assistant", { exact: true })),
        ),
      ).toBe(true);

      // On short windows the page itself scrolls to the question box.
      if (WINDOWS[name].height < 480) return;
      await assistant.question.fill("Draft\nof\nfour\nlines");
      expect(await topOf(root)).toBe(top);
    });
  });
}

test("the header and question box stay in place on tall windows", async ({
  page,
  api,
  assistant,
}) => {
  await assistant.open();
  api.reply(generated(PARAGRAPHS));
  await assistant.send("Question");
  await expect(assistant.reply().root).toContainText("paragraph 14");
  await assistant.conversation.hover();
  await page.mouse.wheel(0, 5000);
  await expect
    .poll(() => assistant.conversation.evaluate((e) => e.scrollTop))
    .toBeGreaterThan(500);
  await expect(page.getByRole("banner")).toBeInViewport({ ratio: 1 });
  await expect(assistant.ask).toBeInViewport({ ratio: 1 });
});

test("a reply does not move a user who scrolled away", async ({
  page,
  api,
  assistant,
}) => {
  await assistant.open();
  api.reply(generated(PARAGRAPHS));
  await assistant.send("First");
  await expect(assistant.reply().root).toContainText("paragraph 14");
  const held = api.hold();
  await assistant.send("Second");
  await expect(assistant.messages).toHaveCount(4);
  const scrollTop = () =>
    assistant.conversation.evaluate((e) => Math.round(e.scrollTop));
  const end = await scrollTop();
  await assistant.conversation.hover();
  await page.mouse.wheel(0, -600);
  await expect.poll(scrollTop).toBeLessThan(end);
  // The wheel may scroll smoothly: wait until it has stopped.
  let before = -1;
  await expect
    .poll(async () => {
      const last = before;
      before = await scrollTop();
      return before === last;
    })
    .toBe(true);

  held.reply(generated("Second reply [Source 1]"));
  await expect(assistant.reply(1).root).toContainText("Second reply");
  expect(await scrollTop()).toBe(before);
});
