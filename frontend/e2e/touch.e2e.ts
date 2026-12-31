import { focusOutline, sidewaysOverflow } from "./support/page.ts";
import { generated } from "./support/responses.ts";
import { expect, test } from "./support/test.ts";

// A desktop browser that imitates a phone's screen, touch and user agent. Not a
// phone: no real on-screen keyboard, browser toolbars or VoiceOver.

test("a conversation by touch @touch", async ({ page, api, assistant }) => {
  await assistant.open();
  api.reply(generated("Placeholder [Source 1]. Again [Source 1]."));
  await assistant.question.tap();
  await assistant.question.fill("Question");
  await assistant.ask.tap();
  const reply = assistant.reply();
  await expect(reply.source(1)).toBeAttached();
  expect(await sidewaysOverflow(page)).toEqual([]);

  await reply.reference(1, 1).tap();
  await expect(reply.source(1)).toBeFocused();
  await reply.details(1).tap();
  await expect(reply.source(1).getByText("passage-1")).toBeVisible();
  await reply.back(1).tap();
  await expect(reply.reference(1, 1)).toBeFocused();
  // After a tap, too, it must be visible which reference was used.
  const outline = await focusOutline(reply.reference(1, 1));
  expect(outline.style).toBe("solid");
  expect(outline.contrast).toBeGreaterThanOrEqual(3);
});

test("the menu by touch, with large enough targets @touch", async ({
  page,
  assistant,
}) => {
  await assistant.open();
  await page.getByRole("button", { name: "Menu" }).tap();
  const menu = page.getByRole("dialog", { name: "Menu" });
  await expect(menu).toBeVisible();
  for (const target of [
    menu.getByRole("button", { name: "Close" }),
    menu.getByRole("link", { name: "Assistant" }),
    menu.getByRole("link", { name: "About" }),
  ]) {
    const box = await target.boundingBox();
    expect(box?.height).toBeGreaterThanOrEqual(44);
  }
  await menu.getByRole("link", { name: "About" }).tap();
  await expect(menu).toBeHidden();
  await expect(
    page.getByRole("heading", { name: "About this assistant" }),
  ).toBeVisible();
});
