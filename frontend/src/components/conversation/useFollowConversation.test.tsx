import { act, fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../../App.tsx";
import { GENERATED } from "../../test/askResponses.ts";
import { createDeferredService } from "../../test/deferredService.ts";

// jsdom has no layout, so this fakes one scrolling region whose last message
// ends 40px above the end of the content. Real layout is checked in browsers.
const PADDING = 40;
const layout = { view: 400, content: 1000, item: 80, question: 80, top: 0 };
const end = () => Math.max(layout.content - layout.view, 0);
const itemTop = () => layout.content - PADDING - layout.item - layout.top;
/** The question sits 24px above its placeholder or reply. */
const questionTop = () => itemTop() - 24 - layout.question;
const resizeCallbacks = new Set<() => void>();

const region = () => screen.getByRole("region", { name: "Conversation" });

/** The user scrolls to a position. */
function userScrollsTo(top: number) {
  layout.top = top;
  fireEvent.scroll(region());
}

type Order = "scroll first" | "observer first";

/**
 * The question box or validation line changes the room for messages. Browsers
 * then clamp the position, and report that as a scroll event either before or
 * after the resize observer runs.
 */
function composerTakes(pixels: number, order: Order = "scroll first") {
  layout.view -= pixels;
  const clamped = layout.top > end();
  if (clamped) layout.top = end();
  if (clamped && order === "scroll first") fireEvent.scroll(region());
  resizeCallbacks.forEach((callback) => {
    callback();
  });
  if (clamped && order === "observer first") fireEvent.scroll(region());
}

function setUp() {
  const deferred = createDeferredService();
  render(<App answerService={deferred.service} />);
  const element = region();
  element.style.overflowY = "auto";
  Object.defineProperties(element, {
    clientHeight: { get: () => layout.view },
    scrollHeight: { get: () => layout.content },
    scrollTop: {
      get: () => layout.top,
      set: (top: number) => {
        layout.top = Math.min(Math.max(top, 0), end());
      },
    },
  });
  return deferred;
}

function ask(question = "Question") {
  const input = screen.getByRole("textbox", { name: "Your question" });
  fireEvent.change(input, { target: { value: question } });
  fireEvent.keyDown(input, { key: "Enter", keyCode: 13 });
}

/** The reply replaces the placeholder and makes the content taller. */
async function reply(
  { call }: ReturnType<typeof createDeferredService>,
  height: number,
) {
  layout.content += height - layout.item;
  layout.item = height;
  await call(0).answer("Reply");
}

beforeEach(() => {
  window.history.replaceState(null, "", "/");
  Object.assign(layout, {
    view: 400,
    content: 1000,
    item: 80,
    question: 80,
    top: 0,
  });
  resizeCallbacks.clear();
  vi.stubGlobal(
    "ResizeObserver",
    class {
      readonly #run: () => void;
      constructor(callback: () => void) {
        this.#run = callback;
      }
      observe() {
        resizeCallbacks.add(this.#run);
      }
      disconnect() {
        resizeCallbacks.delete(this.#run);
      }
    },
  );
  const isQuestion = (element: Element) => element.nextElementSibling !== null;
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(
    function (this: Element) {
      if (this.tagName !== "LI") return new DOMRect(0, 0, 300, layout.view);
      return isQuestion(this)
        ? new DOMRect(0, questionTop(), 300, layout.question)
        : new DOMRect(0, itemTop(), 300, layout.item);
    },
  );
  vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(function (
    this: Element,
  ) {
    const top = isQuestion(this) ? questionTop() : itemTop();
    layout.top = Math.min(Math.max(layout.top + top - 16, 0), end());
  });
  return () => {
    vi.unstubAllGlobals();
  };
});

it("scrolls the user's own question into view", () => {
  setUp();
  ask();
  expect(layout.top).toBe(end());
});

it.each([
  ["a growing draft", [24, 24, 36]],
  ["an overlong draft and its error", [84, 28]],
  ["a draft that grows and shrinks", [84, 28, -28, -84]],
])("follows the reply after %s", async (_name, changes) => {
  const deferred = setUp();
  ask();
  for (const pixels of changes) {
    composerTakes(pixels);
    expect(layout.top).toBe(end());
  }

  await reply(deferred, 150);

  expect(layout.top).toBe(end());
});

it("does not move a user who scrolled up, whatever the composer does", async () => {
  const deferred = setUp();
  ask();
  userScrollsTo(300);
  composerTakes(112);
  composerTakes(-112);
  expect(layout.top).toBe(300);

  await reply(deferred, 150);

  expect(layout.top).toBe(300);
});

it("treats one press of the up arrow key as scrolling away", async () => {
  const deferred = setUp();
  ask();
  const top = end() - 40;
  userScrollsTo(top);
  await reply(deferred, 150);
  expect(layout.top).toBe(top);
});

it("follows again after the user returns to the end", async () => {
  const deferred = setUp();
  ask();
  userScrollsTo(100);
  userScrollsTo(end());
  composerTakes(112);
  await reply(deferred, 150);
  expect(layout.top).toBe(end());
});

describe.each(["scroll first", "observer first"] as const)(
  "when a size change clamps the position, %s",
  (order) => {
    it("does not mistake it for the user returning", async () => {
      const deferred = setUp();
      ask();
      composerTakes(112, order);
      userScrollsTo(end() - 60);
      // The extra room shows the end, and then is taken away again.
      composerTakes(-112, order);
      const top = layout.top;
      composerTakes(112, order);
      expect(layout.top).toBe(top);
      await reply(deferred, 150);
      expect(layout.top).toBe(top);
    });

    it("keeps following a user at the end", async () => {
      const deferred = setUp();
      ask();
      composerTakes(112, order);
      composerTakes(-112, order);
      composerTakes(50, order);
      expect(layout.top).toBe(end());
      await reply(deferred, 150);
      expect(layout.top).toBe(end());
    });

    it("still notices the user scrolling afterwards", async () => {
      const deferred = setUp();
      ask();
      composerTakes(112, order);
      composerTakes(-112, order);
      userScrollsTo(200);
      composerTakes(50, order);
      expect(layout.top).toBe(200);

      userScrollsTo(end());
      composerTakes(50, order);
      expect(layout.top).toBe(end());
      await reply(deferred, 150);
      expect(layout.top).toBe(end());
    });
  },
);

it("follows after one scroll to the end past an unseen, taller reply", async () => {
  const deferred = setUp();
  ask();
  userScrollsTo(100);
  await reply(deferred, 300);
  expect(layout.top).toBe(100);

  userScrollsTo(end());
  composerTakes(112);

  expect(layout.top).toBe(end());
});

describe("a new question that does not fit with its placeholder", () => {
  it.each([
    ["on a short window", 150, 80],
    // Aligning it moves less than the distance that still counts as the end.
    ["when it is cut off by a few pixels", 210, 80],
    ["when the question is taller than the window", 400, 700],
  ])("shows from its start %s, then the reply", async (_n, view, question) => {
    Object.assign(layout, { view, question });
    const deferred = setUp();
    ask();
    expect(questionTop()).toBe(16);

    // Drafting the next question does not move it.
    composerTakes(24);
    expect(questionTop()).toBe(16);

    await reply(deferred, 60);
    expect(layout.top).toBe(end());
  });
});

it("shows a long reply from its beginning and stays there", async () => {
  const deferred = setUp();
  ask();
  await reply(deferred, 900);
  expect(itemTop()).toBe(16);

  composerTakes(112);
  composerTakes(-112);
  expect(itemTop()).toBe(16);
});

it("shows the user's next question even after scrolling away", async () => {
  const deferred = setUp();
  ask();
  await reply(deferred, 150);
  userScrollsTo(0);
  act(() => {
    ask("Next");
  });
  expect(layout.top).toBe(end());
});

describe("technical details", () => {
  const DETAILS = 300;
  const details = () => {
    const element = screen.getByText("Technical details").parentElement;
    if (!(element instanceof HTMLDetailsElement)) throw new Error("No details");
    return element;
  };
  type Way = "summary" | "script" | "find-in-page";
  /**
   * Opens or closes the details. After a click or a script, the mutation observer
   * runs before the resize observer. Chrome's find-in-page sends no click, and
   * there the resize observer runs first. This only simulates that order: the
   * real find-in-page was checked in a browser.
   */
  async function toggleDetails(pixels: number, way: Way = "summary") {
    const wasOpen = details().open;
    if (way === "summary") fireEvent.click(screen.getByText(/^Technical/));
    else details().open = !wasOpen;
    expect(details().open).toBe(!wasOpen);
    if (way !== "find-in-page") await Promise.resolve();
    layout.content += pixels;
    layout.item += pixels;
    layout.top = Math.min(layout.top, end());
    resizeCallbacks.forEach((callback) => {
      callback();
    });
    await Promise.resolve();
  }
  async function answered() {
    const deferred = setUp();
    ask();
    layout.content += 220;
    layout.item = 300;
    await deferred.call(0).answer(GENERATED.answer, GENERATED);
    expect(layout.top).toBe(end());
    return deferred;
  }

  describe.each<Way>(["summary", "script", "find-in-page"])("by %s", (way) => {
    it("do not move the user when opened or closed", async () => {
      await answered();
      const top = layout.top;
      await toggleDetails(DETAILS, way);
      expect(layout.top).toBe(top);
      // Nor afterwards: the user is reading them.
      composerTakes(24);
      expect(layout.top).toBe(top);
      composerTakes(-24);
      await toggleDetails(-DETAILS, way);
      expect(layout.top).toBe(top);
    });

    it("leave a user at the end following again once closed", async () => {
      await answered();
      await toggleDetails(DETAILS, way);
      await toggleDetails(-DETAILS, way);
      composerTakes(112);
      expect(layout.top).toBe(end());
    });

    it("keep their place when opened further up", async () => {
      await answered();
      userScrollsTo(200);
      await toggleDetails(DETAILS, way);
      await toggleDetails(-DETAILS, way);
      composerTakes(24);
      expect(layout.top).toBe(200);
    });

    it("stay at a match the browser scrolled to", async () => {
      await answered();
      await toggleDetails(DETAILS, way);
      userScrollsTo(layout.top + 50);
      const top = layout.top;
      composerTakes(24);
      expect(layout.top).toBe(top);
    });
  });

  it("are observed in the message list only, until it is left", async () => {
    const observe = vi.spyOn(MutationObserver.prototype, "observe");
    const disconnect = vi.spyOn(MutationObserver.prototype, "disconnect");
    await answered();
    const forOpen = observe.mock.calls.flatMap(([target, options], index) =>
      options?.attributeFilter?.includes("open")
        ? [{ target, observer: observe.mock.contexts[index] }]
        : [],
    );
    expect(forOpen).toHaveLength(1);
    expect(forOpen[0]?.target).toBe(region().querySelector("ol"));
    expect(disconnect.mock.contexts).not.toContain(forOpen[0]?.observer);

    window.history.replaceState(null, "", "#/about");
    fireEvent(window, new HashChangeEvent("hashchange"));

    expect(disconnect.mock.contexts).toContain(forOpen[0]?.observer);
    expect(resizeCallbacks.size).toBe(0);
  });

  it("are not left when a reply arrives, but a new question is shown", async () => {
    const { call } = await answered();
    layout.item = 80;
    ask("Next");
    expect(layout.top).toBe(end());
    await toggleDetails(DETAILS);
    const top = layout.top;
    layout.content += 200;
    layout.item = 280;
    await call(1).answer("Reply");
    expect(layout.top).toBe(top);

    layout.item = 80;
    ask("Another");
    expect(layout.top).toBe(end());
  });
});
