import { WINDOWS } from "./support/page.ts";
import { expect, test } from "./support/test.ts";

test("links, the Back button and addresses select the view", async ({
  page,
  assistant,
}) => {
  await assistant.open();
  const about = page.getByRole("heading", { name: "About this assistant" });
  const chat = page.getByRole("heading", { level: 1, name: "Assistant" });
  await expect(chat).toBeAttached();
  await expect(page).toHaveTitle("Army Fitness AI Assistant");

  await assistant.goTo("About");
  await expect(about).toBeVisible();
  await expect(page).toHaveTitle("About | Army Fitness AI Assistant");
  await expect(page).toHaveURL(/#\/about$/);
  await expect(
    page.getByRole("link", { name: "About", exact: true }),
  ).toHaveAttribute("aria-current", "page");
  // Scrolling keys act on what has focus.
  await expect(
    page.getByRole("region", { name: "About this assistant" }),
  ).toBeFocused();

  await page.goBack();
  await expect(chat).toBeAttached();
  await expect(assistant.conversation).toBeFocused();
  await page.goForward();
  await expect(about).toBeVisible();
  await page.reload();
  await expect(about).toBeVisible();
  await assistant.open("#/unknown");
  await expect(chat).toBeAttached();
});

test("the skip link goes to the content without changing the view", async ({
  page,
  assistant,
}) => {
  await assistant.open();
  const skip = page.getByRole("link", { name: "Skip to main content" });
  await skip.focus();
  await expect(skip).toBeInViewport();
  await skip.press("Enter");
  await expect(assistant.conversation).toBeFocused();
  await expect(page).toHaveURL(/#\/$/);
});

test.describe("the menu on a narrow window", () => {
  test.use({ viewport: WINDOWS.phone });

  test("opens, keeps focus inside and closes with Escape", async ({
    page,
    assistant,
  }) => {
    await assistant.open();
    const button = page.getByRole("button", { name: "Menu" });
    const menu = page.getByRole("dialog", { name: "Menu" });
    await button.click();
    await expect(menu).toBeVisible();
    // The page behind is inert: not even a script can focus it.
    await assistant.question.evaluate((element) => {
      element.focus();
    });
    await expect(assistant.question).not.toBeFocused();

    for (let press = 0; press < 8; press += 1) {
      await page.keyboard.press("Tab");
      // In some browsers focus passes through the browser's own controls.
      const outside = await page.evaluate(() => {
        const focused = document.activeElement;
        return focused !== document.body && focused?.closest("dialog") === null;
      });
      expect(outside, `after ${String(press + 1)} presses`).toBe(false);
    }

    await page.keyboard.press("Escape");
    await expect(menu).toBeHidden();
    await expect(button).toBeFocused();
  });

  test("closes when a view is chosen, and focuses the view", async ({
    page,
    assistant,
  }) => {
    await assistant.open();
    await assistant.goTo("About");
    await expect(page.getByRole("dialog")).toBeHidden();
    await expect(
      page.getByRole("region", { name: "About this assistant" }),
    ).toBeFocused();
  });

  test("closes with the Back button, the backdrop and a wider window", async ({
    page,
    assistant,
  }) => {
    await assistant.open();
    await assistant.goTo("About");
    const button = page.getByRole("button", { name: "Menu" });
    const menu = page.getByRole("dialog", { name: "Menu" });

    await button.click();
    await expect(menu).toBeVisible();
    await page.goBack();
    await expect(menu).toBeHidden();
    await expect(assistant.conversation).toBeFocused();

    await button.click();
    await expect(menu).toBeVisible();
    await page.mouse.click(WINDOWS.phone.width - 10, 400);
    await expect(menu).toBeHidden();

    await button.click();
    await expect(menu).toBeVisible();
    await page.setViewportSize(WINDOWS.desktop);
    await expect(menu).toBeHidden();
    await expect(
      page.getByRole("link", { name: "About", exact: true }),
    ).toBeVisible();
  });
});
