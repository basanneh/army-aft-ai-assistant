// Adds DOM matchers such as toBeInTheDocument() to Vitest's expect.
import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

// Tests import describe/it/expect explicitly (no Vitest globals), so Testing
// Library cannot register its automatic cleanup; unmount after each test here.
afterEach(() => {
  cleanup();
});

// jsdom implements neither modal dialogs nor matchMedia. These stand-ins only
// open, close and never match. Focus trapping, Escape and breakpoints are
// browser behaviour and must be checked in a real browser.
HTMLDialogElement.prototype.showModal = function () {
  this.open = true;
};
HTMLDialogElement.prototype.close = function () {
  this.open = false;
};
window.matchMedia = (query) =>
  Object.assign(new EventTarget(), {
    matches: false,
    media: query,
    onchange: null,
    addListener: () => undefined,
    removeListener: () => undefined,
  });
