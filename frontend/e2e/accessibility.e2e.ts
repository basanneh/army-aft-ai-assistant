import type { Page } from "@playwright/test";
import { focusOutline, WINDOWS } from "./support/page.ts";
import { generated } from "./support/responses.ts";
import { expect, test } from "./support/test.ts";

const REPLY = generated("Placeholder [Source 1]. Again [Source 1].");

/** Records every change of the live region, as assistive technology gets it. */
async function recordAnnouncements(page: Page) {
  const log = await page.evaluateHandle(() => {
    const region = document.querySelector("[role=status]");
    if (region === null) throw new Error("No live region");
    const texts: string[] = [];
    const observer = new MutationObserver(() => {
      texts.push(region.textContent);
    });
    observer.observe(region, {
      childList: true,
      characterData: true,
      subtree: true,
    });
    return {
      texts,
      region,
      stop: () => {
        observer.disconnect();
      },
    };
  });
  return {
    /** What was announced. Fails if the region itself was replaced. */
    read: () =>
      log.evaluate(({ texts, region }) => {
        if (!region.isConnected)
          throw new Error("The live region was replaced");
        return texts;
      }),
    stop: () =>
      log.evaluate(({ stop }) => {
        stop();
      }),
  };
}

test("landmarks, headings and controls have names", async ({
  page,
  assistant,
}) => {
  await assistant.open();
  await expect(page.locator("body")).toMatchAriaSnapshot(`
    - link "Skip to main content"
    - status
    - banner:
      - paragraph: Army Fitness AI Assistant
      - paragraph: Unofficial
    - navigation "Main":
      - list:
        - listitem:
          - link "Assistant"
        - listitem:
          - link "About"
    - main:
      - heading "Assistant" [level=1]
      - region "Conversation":
        - heading "Questions about Army drills and exercises" [level=2]
      - form "Ask a question":
        - textbox "Your question"
        - button "Ask"
    - contentinfo: /Not affiliated with or endorsed by the U\\.S\\. Army/
  `);
});

test("a reply's references and sources have names and descriptions", async ({
  api,
  assistant,
}) => {
  await assistant.open();
  api.reply(REPLY);
  await assistant.send("Question");
  const reply = assistant.reply();
  await expect(reply.root).toMatchAriaSnapshot(`
    - listitem:
      - paragraph:
        - text: Placeholder
        - button "[Source 1]"
        - text: . Again
        - button "[Source 1]"
      - list "Sources for this reply":
        - listitem:
          - group "Source 1":
            - term: Publication
            - definition: ATP 7-22.02, Holistic Health and Fitness Drills and Exercises
            - button "Back to answer"
  `);
  // Every card has these controls. The description says which card.
  await expect(reply.back(1)).toHaveAccessibleDescription("Source 1");
  await expect(reply.details(1)).toHaveAccessibleDescription("Source 1");
});

test("each event is announced once, without the reply's text", async ({
  page,
  api,
  assistant,
}) => {
  await assistant.open();
  const announcements = await recordAnnouncements(page);
  api.reply(REPLY);
  await assistant.send("First");
  await expect(assistant.status).toHaveText("Reply received.");
  const held = api.hold();
  await assistant.send("Second");
  await expect(assistant.status).toHaveText("Waiting for a reply…");
  // The same region is used while another view is shown.
  await assistant.goTo("About");
  held.fail("server_busy");
  await expect(assistant.status).toHaveText(
    "The request failed. You can try again.",
  );
  expect(await announcements.read()).toEqual([
    "Waiting for a reply…",
    "Reply received.",
    "Waiting for a reply…",
    "The request failed. You can try again.",
  ]);
  await announcements.stop();
});

test.describe("with the menu open", () => {
  test.use({ viewport: WINDOWS.phone });

  test("an announcement waits until the menu closes", async ({
    page,
    api,
    assistant,
  }) => {
    await assistant.open();
    const held = api.hold();
    await assistant.send("Question");
    await expect(assistant.status).toHaveText("Waiting for a reply…");
    const announcements = await recordAnnouncements(page);
    await page.getByRole("button", { name: "Menu" }).click();
    held.reply(REPLY);
    await expect(assistant.reply().root).toContainText("Placeholder");
    // The region behind the menu is inert: a change now would be lost.
    expect(await announcements.read()).toEqual([]);
    await page.keyboard.press("Escape");
    await expect(assistant.status).toHaveText("Reply received.");
    expect(await announcements.read()).toEqual(["Reply received."]);
    await announcements.stop();
  });
});

test("everything can be done with the keyboard, in a sensible order", async ({
  page,
  api,
  assistant,
}) => {
  await assistant.open();
  api.reply(REPLY);
  await assistant.send("Question");
  const reply = assistant.reply();
  await expect(reply.source(1)).toBeVisible();

  const summary = reply.details(1);
  const stops = [
    page.getByRole("link", { name: "Skip to main content" }),
    page.getByRole("link", { name: "Assistant", exact: true }),
    page.getByRole("link", { name: "About", exact: true }),
    assistant.conversation,
    reply.reference(1, 0),
    reply.reference(1, 1),
    summary,
    reply.back(1),
    assistant.question,
    assistant.ask,
  ];
  await stops[0]?.focus();
  for (const [index, stop] of stops.entries()) {
    if (index > 0) await page.keyboard.press("Tab");
    await expect(stop, `stop ${String(index + 1)}`).toBeFocused();
    const { style, width, contrast } = await focusOutline(stop);
    expect(style, `outline of stop ${String(index + 1)}`).toBe("solid");
    expect(width).toBeGreaterThanOrEqual(2);
    expect(contrast).toBeGreaterThanOrEqual(3);
  }

  // The whole citation journey, backwards from the question box.
  await reply.reference(1, 1).focus();
  await page.keyboard.press("Enter");
  await expect(reply.source(1)).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(summary).toBeFocused();
  await page.keyboard.press("Space");
  await expect(reply.source(1).getByText("passage-1")).toBeVisible();
  await page.keyboard.press("Tab");
  await page.keyboard.press("Space");
  await expect(reply.reference(1, 1)).toBeFocused();
});

test("scrolling keys act on a view as soon as it opens", async ({
  page,
  assistant,
}) => {
  await page.setViewportSize({ width: 1440, height: 520 });
  await assistant.open();
  await assistant.goTo("About");
  const about = page.getByRole("region", { name: "About this assistant" });
  await expect(about).toBeFocused();
  await page.keyboard.press("PageDown");
  await expect
    .poll(() => about.evaluate((e) => e.scrollTop))
    .toBeGreaterThan(100);
});
