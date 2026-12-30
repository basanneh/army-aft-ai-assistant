import { describe, expect, it } from "vitest";
import { checkQuestion, countCharacters } from "./question.ts";

describe("checkQuestion", () => {
  it.each([
    ["one character", "a"],
    ["exactly 1,000 characters", "a".repeat(1000)],
    ["1,000 emoji, which are 2,000 UTF-16 units", "😀".repeat(1000)],
    ["surrounding whitespace", "  What is CD2?\n"],
    ["several lines", "a\nb"],
    // Python's str.strip() keeps U+FEFF, so the API accepts it.
    ["a byte order mark", "\uFEFF"],
  ])("accepts %s", (_name, text) => {
    expect(checkQuestion(text)).toBeNull();
  });

  it.each([
    ["nothing", "", "blank"],
    ["whitespace", " \t\n ", "blank"],
    // Python's str.strip() removes these, so the API rejects them.
    ["Python-only whitespace", "\x1c\x85", "blank"],
    ["1,001 characters", "a".repeat(1001), "too_long"],
    ["1,001 emoji", "😀".repeat(1001), "too_long"],
    ["a NUL character", "a\0b", "invalid_characters"],
    ["half an emoji", "a\uD83D", "invalid_characters"],
  ])("rejects %s", (_name, text, problem) => {
    expect(checkQuestion(text)).toBe(problem);
  });
});

it("counts an emoji as one character", () => {
  expect(countCharacters("a😀")).toBe(2);
});
