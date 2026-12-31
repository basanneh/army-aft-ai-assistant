import { sidewaysOverflow, WINDOW_NAMES, WINDOWS } from "./support/page.ts";
import { expect, test } from "./support/test.ts";

// In FE-004 one check of this page, for content and sideways scrolling together,
// failed once. The cause was never found, so each part has its own test here,
// and none of them waits for a wrong state to become right. Every test loads
// the page for the first time in a new browser context.

test("About says what the assistant is, and is not", async ({
  page,
  assistant,
}) => {
  await assistant.open("#/about");
  const text = await page
    .getByRole("region", { name: "About this assistant" })
    .innerText();
  for (const expected of [
    /sends\s+it, with the passages it found, to Claude, an AI model from\s+Anthropic/,
    /Do not enter personal, medical or sensitive information/,
    /not an official U\.S\. Army\s+application/,
    /limited to one publication: ATP 7-22\.02/,
    /does not cover Army Fitness Test \(AFT\) scores or standards/,
    /does not show that the passage supports the statement/,
  ]) {
    expect(text).toMatch(expected);
  }
});

test("About does not call the assistant simulated", async ({
  page,
  assistant,
}) => {
  await assistant.open("#/about");
  const text = await page
    .getByRole("region", { name: "About this assistant" })
    .innerText();
  expect(text.length).toBeGreaterThan(1000);
  expect(text).not.toMatch(/simulated|demonstration/i);
});

for (const name of WINDOW_NAMES) {
  test.describe(name, () => {
    test.use({ viewport: WINDOWS[name] });

    test("About does not scroll sideways on its first load", async ({
      page,
      assistant,
    }) => {
      await assistant.open("#/about");
      expect(await sidewaysOverflow(page)).toEqual([]);
    });
  });
}
