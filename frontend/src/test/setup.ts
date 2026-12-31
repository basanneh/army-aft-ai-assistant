// Adds DOM matchers such as toBeInTheDocument() to Vitest's expect.
import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

// Tests import describe/it/expect explicitly (no Vitest globals), so Testing
// Library cannot register its automatic cleanup; unmount after each test here.
afterEach(() => {
  cleanup();
});

// jsdom implements neither modal dialogs nor matchMedia. These stand-ins open,
// close, return focus as browsers do, and never match. Focus trapping, inert
// content, Escape and breakpoints must be checked in a real browser.
const openedFrom = new WeakMap<HTMLDialogElement, Element | null>();
HTMLDialogElement.prototype.showModal = function () {
  openedFrom.set(this, document.activeElement);
  this.open = true;
};
HTMLDialogElement.prototype.close = function () {
  if (!this.open) return;
  this.open = false;
  const opener = openedFrom.get(this);
  if (opener instanceof HTMLElement) opener.focus();
  // Browsers send this later, as a separate task.
  queueMicrotask(() => this.dispatchEvent(new Event("close")));
};
window.matchMedia = (query) =>
  Object.assign(new EventTarget(), {
    matches: false,
    media: query,
    onchange: null,
    addListener: () => undefined,
    removeListener: () => undefined,
  });

// jsdom does not lay out or scroll. Scrolling is checked in a real browser.
Element.prototype.scrollIntoView = () => undefined;
window.ResizeObserver = class {
  observe = () => undefined;
  unobserve = () => undefined;
  disconnect = () => undefined;
};
// As in current browsers. Tests of the fallback override it.
CSS.supports = () => true;
