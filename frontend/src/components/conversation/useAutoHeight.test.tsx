import { act, fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../../App.tsx";
import { createDeferredService } from "../../test/deferredService.ts";

// jsdom has no layout. Each line of text is 24px tall, plus 16px of padding,
// and the box has 2px of borders. The CSS limits are checked in real browsers.
let linesPerParagraph = 1;
beforeEach(() => {
  linesPerParagraph = 1;
  window.history.replaceState(null, "", "/");
  vi.spyOn(
    HTMLTextAreaElement.prototype,
    "scrollHeight",
    "get",
  ).mockImplementation(function (this: HTMLTextAreaElement) {
    return this.value.split("\n").length * linesPerParagraph * 24 + 16;
  });
  vi.spyOn(
    HTMLTextAreaElement.prototype,
    "offsetHeight",
    "get",
  ).mockReturnValue(42);
  vi.spyOn(
    HTMLTextAreaElement.prototype,
    "clientHeight",
    "get",
  ).mockReturnValue(40);
});

const input = () => screen.getByRole("textbox", { name: "Your question" });
const type = (value: string) =>
  fireEvent.change(input(), { target: { value } });
function goTo(hash: string) {
  act(() => {
    window.history.replaceState(null, "", hash);
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  });
}

describe("without field-sizing support", () => {
  beforeEach(() => {
    vi.spyOn(CSS, "supports").mockReturnValue(false);
    render(<App answerService={createDeferredService().service} />);
  });

  it("fits typed, pasted and deleted text", () => {
    expect(input()).toHaveStyle({ height: "42px" });
    type("one\ntwo\nthree");
    expect(input()).toHaveStyle({ height: "90px" });
    type("one");
    expect(input()).toHaveStyle({ height: "42px" });
  });

  it("shrinks after sending", () => {
    type("one\ntwo\nthree");
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(input()).toHaveValue("");
    expect(input()).toHaveStyle({ height: "42px" });
  });

  it("fits a draft restored after visiting About", () => {
    type("one\ntwo");
    goTo("#/about");
    goTo("#/");
    expect(input()).toHaveValue("one\ntwo");
    expect(input()).toHaveStyle({ height: "66px" });
  });

  it("fits again when the window width changes the wrapping", () => {
    type("one long line");
    linesPerParagraph = 2;
    fireEvent(window, new Event("resize"));
    expect(input()).toHaveStyle({ height: "66px" });
  });

  it("releases the row height it holds while measuring", () => {
    type("one\ntwo");
    expect(input().parentElement?.style.height).toBe("");
  });
});

it("leaves the height to CSS where field-sizing is supported", () => {
  render(<App answerService={createDeferredService().service} />);
  type("one\ntwo\nthree");
  expect(input().style.height).toBe("");
});
