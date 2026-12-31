import {
  act,
  createEvent,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App.tsx";
import { createDeferredService } from "../test/deferredService.ts";

function goTo(hash: string) {
  act(() => {
    window.history.replaceState(null, "", hash);
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  });
}

const input = () => screen.getByRole("textbox", { name: "Your question" });
const askButton = () => screen.getByRole("button", { name: "Ask" });
const status = () => screen.getByRole("status");
const items = () =>
  within(screen.getByRole("region", { name: "Conversation" })).queryAllByRole(
    "listitem",
  );
const type = (value: string) =>
  fireEvent.change(input(), { target: { value } });
const press = (init: KeyboardEventInit = {}) =>
  fireEvent.keyDown(input(), { key: "Enter", keyCode: 13, ...init });

function setUp(demonstration = true) {
  const deferred = createDeferredService(demonstration);
  render(<App answerService={deferred.service} />);
  return deferred;
}

beforeEach(() => {
  window.history.replaceState(null, "", "/");
});

describe("conversation", () => {
  it("goes from empty to waiting to answered", async () => {
    const { calls, call } = setUp();
    expect(items()).toHaveLength(0);

    type("  What is CD2?\n");
    fireEvent.click(askButton());

    expect(calls.map(({ question }) => question)).toEqual(["  What is CD2?\n"]);
    expect(input()).toHaveValue("");
    expect(input()).toHaveFocus();
    expect(status()).toHaveTextContent("Waiting for a reply…");
    expect(items()).toHaveLength(2);
    expect(items()[0]).toHaveTextContent(/^You\s*What is CD2\?/);
    expect(askButton()).toHaveAttribute("aria-disabled", "true");

    await call(0).answer("A reply");

    expect(items()[1]).toHaveTextContent("A reply");
    expect(status()).toHaveTextContent("Demonstration reply received.");
    expect(askButton()).toHaveAttribute("aria-disabled", "false");
  });

  it("sends each question alone, without earlier messages", async () => {
    const { service, call } = setUp();
    const ask = vi.spyOn(service, "ask");
    type("First");
    press();
    await call(0).answer("Reply");
    type("Second");
    press();

    expect(ask.mock.lastCall).toEqual(["Second", expect.any(AbortSignal)]);
    expect(items()).toHaveLength(4);
  });

  it("labels simulated replies, and only those", async () => {
    const { call } = setUp();
    type("Question");
    press();
    await call(0).answer("Reply");
    expect(items()[1]).toHaveTextContent("Demonstration, not Army guidance");
  });

  it("uses a substituted service without demonstration labels", async () => {
    const { call } = setUp(false);
    type("Question");
    press();
    await call(0).answer("Reply");

    expect(items()[1]).toHaveTextContent(/^Assistant\s*Reply$/);
    expect(status()).toHaveTextContent("Reply received.");
    expect(screen.getByRole("main")).not.toHaveTextContent(
      /simulated|demonstration/i,
    );
  });

  it("shows messages as plain text", async () => {
    const { call } = setUp();
    const html = '<img src=x onerror="alert(1)"> **bold** [Source 1]';
    type(html);
    press();
    await call(0).answer(`${html}\nsecond line`);

    expect(items()[0]).toHaveTextContent(html);
    expect(within(screen.getByRole("main")).queryByRole("img")).toBeNull();
    expect(
      screen.getByText((_, element) =>
        element?.tagName === "P"
          ? element.textContent === `${html}\nsecond line`
          : false,
      ),
    ).toHaveClass("whitespace-pre-wrap");
  });
});

describe("failure", () => {
  it("shows no internal detail and retries in place when asked", async () => {
    const { calls, call } = setUp();
    type("Question");
    press();
    await call(0).fail();

    expect(items()[1]).toHaveTextContent(/something went wrong/i);
    expect(document.body).not.toHaveTextContent("SECRET DETAIL");
    expect(status()).toHaveTextContent("The request failed.");
    expect(calls).toHaveLength(1);

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));

    expect(calls.map(({ question }) => question)).toEqual([
      "Question",
      "Question",
    ]);
    expect(items()).toHaveLength(2);
    expect(screen.getByRole("region", { name: "Conversation" })).toHaveFocus();
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();

    await call(1).answer("Recovered");
    expect(items()[1]).toHaveTextContent("Recovered");
  });

  it("blocks retrying an old failure while another request is pending", async () => {
    const { calls, call } = setUp();
    type("First");
    press();
    await call(0).fail();
    type("Second");
    press();

    const retry = screen.getByRole("button", { name: "Try again" });
    expect(retry).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(retry);

    expect(calls).toHaveLength(2);
  });
});

describe("composer", () => {
  it.each(["", "   ", "\n"])("explains instead of sending %j", (blank) => {
    const { calls } = setUp();
    type(blank);
    expect(screen.getByRole("alert")).toBeEmptyDOMElement();

    fireEvent.click(askButton());

    expect(calls).toHaveLength(0);
    expect(screen.getByRole("alert")).toHaveTextContent("Enter a question.");
    expect(input()).toBeInvalid();
    expect(input()).toHaveFocus();

    type("a");
    expect(screen.getByRole("alert")).toBeEmptyDOMElement();
    expect(input()).toBeValid();
  });

  it("keeps an overlong question and shows its length", () => {
    const { calls } = setUp();
    type("a".repeat(1001));
    press();

    expect(calls).toHaveLength(0);
    expect(input()).toHaveValue("a".repeat(1001));
    expect(screen.getByRole("alert")).toHaveTextContent("1,000 characters");
    expect(screen.getByText("1,001 / 1,000")).toBeInTheDocument();
  });

  it("sends nothing while waiting but lets the next question be drafted", async () => {
    const { calls, call } = setUp();
    type("First");
    press();
    type("Second");
    press();
    fireEvent.click(askButton());

    expect(calls).toHaveLength(1);
    expect(input()).toHaveValue("Second");

    await call(0).answer("Reply");
    expect(calls).toHaveLength(1);
    press();
    expect(calls).toHaveLength(2);
  });

  // Simulated events only: not proof of behaviour in Safari or on phones.
  it.each([
    ["Shift+Enter", { shiftKey: true }, false],
    ["Enter during IME composition", { isComposing: true }, false],
    ["Enter ending composition in Safari", { keyCode: 229 }, false],
    ["another key", { key: "a", keyCode: 65 }, false],
    ["a repeated Enter from a held key", { repeat: true }, true],
  ])("does not send on %s", (_name, init, prevented) => {
    const { calls } = setUp();
    type("Question");
    const event = createEvent.keyDown(input(), {
      key: "Enter",
      keyCode: 13,
      ...init,
    });
    fireEvent(input(), event);

    expect(calls).toHaveLength(0);
    expect(event.defaultPrevented).toBe(prevented);
  });
});

describe("navigation", () => {
  it("keeps the request, conversation and draft while About is open", async () => {
    const { call } = setUp();
    type("Question");
    press();
    type("Unsent");

    goTo("#/about");
    expect(call(0).signal.aborted).toBe(false);
    await call(0).answer("Arrived while away");
    goTo("#/");

    expect(items()[1]).toHaveTextContent("Arrived while away");
    expect(input()).toHaveValue("Unsent");
    expect(screen.getByRole("region", { name: "Conversation" })).toHaveFocus();
  });

  it.each([
    ["success", "Demonstration reply received."],
    ["failure", "The request failed. You can try again."],
  ])("announces a %s that arrives while About is open", async (kind, text) => {
    const { call } = setUp();
    const region = status();
    expect(region).toBeEmptyDOMElement();
    type("Question");
    press();
    goTo("#/about");
    expect(status()).toHaveTextContent("Waiting for a reply…");

    await (kind === "success"
      ? call(0).answer("The whole reply")
      : call(0).fail());

    // The same element throughout, or screen readers would miss the change.
    expect(status()).toBe(region);
    expect(region.textContent).toBe(text);
    goTo("#/");
    expect(status()).toBe(region);
  });

  it("still shows the request as pending on return", () => {
    setUp();
    type("Question");
    press();
    goTo("#/about");
    goTo("#/");

    expect(status()).toHaveTextContent("Waiting for a reply…");
    expect(askButton()).toHaveAttribute("aria-disabled", "true");
  });
});

describe("announcements while the menu is open", () => {
  const openMenu = () => {
    const menu = screen.getByRole("button", { name: "Menu" });
    menu.focus();
    fireEvent.click(menu);
  };
  const closeMenu = async () => {
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    // Browsers report the closing a moment later.
    await act(() => Promise.resolve());
  };
  /** Everything the live region says from now on. */
  const record = () => {
    const said: (string | null)[] = [];
    const region = status();
    const observer = new MutationObserver(() => said.push(region.textContent));
    observer.observe(region, {
      childList: true,
      characterData: true,
      subtree: true,
    });
    return said;
  };

  it.each([
    ["success", "Demonstration reply received."],
    ["failure", "The request failed. You can try again."],
  ])("delivers a %s once, when the menu closes", async (kind, text) => {
    const { call } = setUp();
    type("Question");
    press();
    openMenu();
    const said = record();

    await (kind === "success" ? call(0).answer("Reply") : call(0).fail());
    expect(said).toEqual([]);

    await closeMenu();
    expect(said).toEqual([text]);
    expect(screen.getByRole("button", { name: "Menu" })).toHaveFocus();

    openMenu();
    await closeMenu();
    expect(said).toEqual([text]);
  });

  it("says nothing if nothing changed", async () => {
    setUp();
    type("Question");
    press();
    const said = record();
    openMenu();
    await closeMenu();
    expect(said).toEqual([]);
  });

  it("delivers it when the menu closes by changing view", async () => {
    const { call } = setUp();
    type("Question");
    press();
    openMenu();
    const said = record();
    await call(0).answer("Reply");

    goTo("#/about");
    await act(() => Promise.resolve());

    expect(said).toEqual(["Demonstration reply received."]);
  });

  it("keeps holding back if the menu is reopened at once", async () => {
    const { call } = setUp();
    type("Question");
    press();
    openMenu();
    const said = record();
    await call(0).answer("Reply");

    // The late close event must not count while the menu is open again.
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    openMenu();
    await act(() => Promise.resolve());
    expect(said).toEqual([]);

    await closeMenu();
    expect(said).toEqual(["Demonstration reply received."]);
  });
});

it("stores nothing and contacts nothing", async () => {
  const fetchSpy = vi.spyOn(globalThis, "fetch");
  const { call } = setUp();
  type("Question");
  press();
  await call(0).answer("Reply");

  expect(localStorage).toHaveLength(0);
  expect(sessionStorage).toHaveLength(0);
  expect(document.cookie).toBe("");
  expect(fetchSpy).not.toHaveBeenCalled();
});
