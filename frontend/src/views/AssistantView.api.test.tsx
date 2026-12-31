import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { AskResponse } from "../api/types.ts";
import App from "../App.tsx";
import { createApiAnswerService } from "../chat/apiAnswerService.ts";
import { DEMO_ERROR_QUESTION } from "../chat/demoAnswerService.ts";
import {
  AnswerError,
  FAILURE_MESSAGES,
  type FailureReason,
} from "../chat/failures.ts";
import {
  CONTEXT_BUDGET_EXHAUSTED,
  EMPTY_OUTPUT,
  GENERATED,
  INCOMPLETE,
  INSUFFICIENT_EVIDENCE,
} from "../test/askResponses.ts";
import { createDeferredService } from "../test/deferredService.ts";

const input = () => screen.getByRole("textbox", { name: "Your question" });
const status = () => screen.getByRole("status");
const retry = () => screen.queryByRole("button", { name: "Try again" });
/** The messages, without the sources listed inside them. */
const items = () =>
  Array.from(
    screen
      .getByRole("region", { name: "Conversation" })
      .querySelectorAll("ol > li"),
  );
const type = (value: string) =>
  fireEvent.change(input(), { target: { value } });
function ask(question: string) {
  type(question);
  fireEvent.keyDown(input(), { key: "Enter", keyCode: 13 });
}

function setUp() {
  const deferred = createDeferredService(false);
  render(<App answerService={deferred.service} />);
  return deferred;
}

beforeEach(() => {
  window.history.replaceState(null, "", "/");
});

describe("the application's own service", () => {
  const fetchMock = vi.fn<typeof fetch>();
  const respond = (body: unknown, code = 200) => {
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify(body), { status: code }),
    );
  };
  const askAndWait = async (question: string) => {
    ask(question);
    await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
  };

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("is the API, and each request holds only its own question", async () => {
    render(<App />);
    respond(GENERATED);
    await askAndWait("First");
    respond(INCOMPLETE);
    await askAndWait("Second");

    expect(items()[1]).toHaveTextContent(GENERATED.answer);
    expect(items()[1]).toHaveTextContent(/^Assistant/);
    expect(
      fetchMock.mock.calls.map(([url, init]) => [url, init?.body]),
    ).toEqual([
      ["/api/v1/ask", '{"question":"First"}'],
      ["/api/v1/ask", '{"question":"Second"}'],
    ]);
  });

  it("never replaces a failure with a simulated reply", async () => {
    render(<App />);
    fetchMock.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    await askAndWait("Question");

    expect(items()[1]).toHaveTextContent(FAILURE_MESSAGES.unreachable);
    expect(document.body).not.toHaveTextContent(/simulated|Failed to fetch/);
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it("shows none of the server's own error text", async () => {
    render(<App />);
    respond(
      {
        error: {
          code: "provider_error",
          message: "VENDOR TEXT",
          request_id: "REQUEST-ID",
          details: [],
        },
      },
      502,
    );
    await askAndWait("Question");

    expect(items()[1]).toHaveTextContent(FAILURE_MESSAGES.model_error);
    expect(document.body).not.toHaveTextContent(/VENDOR TEXT|REQUEST-ID/);
  });

  it("gives a question back after a 422, over a blank draft, without resending", async () => {
    render(<App />);
    respond(
      {
        error: {
          code: "invalid_request",
          message: "The request is invalid.",
          request_id: "0",
          details: [{ field: "question", code: "too_long" }],
        },
      },
      422,
    );
    ask("Bad question");
    type(" \n");
    await act(() => new Promise((resolve) => setTimeout(resolve, 50)));

    expect(input()).toHaveValue("Bad question");
    expect(items()).toHaveLength(2);
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it("treats the demonstration's error phrase as a question", async () => {
    render(<App />);
    respond(GENERATED);
    await askAndWait(DEMO_ERROR_QUESTION);

    expect(fetchMock.mock.calls[0]?.[1]?.body).toBe(
      '{"question":"/demo-error"}',
    );
    expect(items()[1]).toHaveTextContent(GENERATED.answer);
  });

  it("passes the whole validated response on, for citations", async () => {
    respond(GENERATED);
    await expect(
      createApiAnswerService().ask("Q", new AbortController().signal),
    ).resolves.toEqual({ text: GENERATED.answer, response: GENERATED });
  });
});

describe("outcomes of a successful request", () => {
  it.each<[string, AskResponse, RegExp, string, boolean]>([
    ["generated", GENERATED, /^Assistant😀 One/, "Reply received.", false],
    [
      "incomplete",
      INCOMPLETE,
      /Partial.*stopped before it was finished.*references in it were not checked/,
      "Incomplete reply received.",
      false,
    ],
    [
      "incomplete without text",
      { ...INCOMPLETE, answer: "" },
      /did not produce an answer/,
      "No answer was produced. You can try again.",
      true,
    ],
    [
      "empty_output",
      EMPTY_OUTPUT,
      /did not produce an answer/,
      "No answer was produced. You can try again.",
      true,
    ],
    [
      "insufficient_evidence",
      INSUFFICIENT_EVIDENCE,
      /no passages.*does not mean ATP 7-22\.02 has no answer/,
      "The search returned no passages.",
      false,
    ],
    [
      "context_budget_exhausted",
      CONTEXT_BUDGET_EXHAUSTED,
      /found passages.*problem with the assistant, not with your question/,
      "A server limit prevented an answer.",
      false,
    ],
  ])("%s", async (_name, response, shown, announced, canRetry) => {
    const { calls, call } = setUp();
    ask("Question");
    await call(0).answer(response.answer, response);

    expect(items()[1]).toHaveTextContent(shown);
    expect(status().textContent).toBe(announced);
    expect(retry() !== null).toBe(canRetry);
    expect(calls).toHaveLength(1);
    // The question box is free for the next question in every case.
    ask("Next");
    expect(calls).toHaveLength(2);
  });

  it("does not show the API's technical sentences", async () => {
    const { call } = setUp();
    for (const [index, response] of [
      INSUFFICIENT_EVIDENCE,
      CONTEXT_BUDGET_EXHAUSTED,
    ].entries()) {
      ask("Question");
      await call(index).answer(response.answer, response);
      expect(document.body).not.toHaveTextContent(response.answer);
    }
  });

  it("asks again after empty output, only when told to", async () => {
    const { calls, call } = setUp();
    ask("Question");
    await call(0).answer("", EMPTY_OUTPUT);
    expect(calls).toHaveLength(1);

    const button = retry();
    if (button === null) throw new Error("No button");
    fireEvent.click(button);
    expect(calls).toHaveLength(2);
    await call(1).answer(GENERATED.answer, GENERATED);
    expect(items()).toHaveLength(2);
    expect(items()[1]).toHaveTextContent(GENERATED.answer);
  });

  it("labels a reply from the backend's mock model as a demonstration", async () => {
    const { call } = setUp();
    ask("Question");
    await call(0).answer(GENERATED.answer, { ...GENERATED, provider: "mock" });

    expect(items()[1]).toHaveTextContent("Demonstration, not Army guidance");
    expect(status()).toHaveTextContent("Demonstration reply received.");
  });

  it("shows markup in an answer as text", async () => {
    const { call } = setUp();
    ask("Question");
    const answer = '<img src=x onerror="alert(1)"><b>bold</b>';
    await call(0).answer(answer, { ...INCOMPLETE, answer });

    expect(items()[1]).toHaveTextContent(answer);
    expect(items()[1]?.querySelector("img, b")).toBeNull();
  });
});

describe("a rejected question", () => {
  const rejected: FailureReason[] = [
    "question_too_long",
    "question_characters",
    "question_rejected",
  ];

  it.each(rejected)("can be corrected and asked again: %s", async (reason) => {
    const { calls, call } = setUp();
    ask("Bad question");
    expect(input()).toHaveValue("");
    await call(0).fail(new AnswerError(reason));

    expect(items()[1]).toHaveTextContent(FAILURE_MESSAGES[reason]);
    expect(status().textContent).toBe(
      "The question was not accepted. You can change it and ask again.",
    );
    // The same question would fail again.
    expect(retry()).toBeNull();
    expect(input()).toHaveValue("Bad question");

    ask("Good question");
    expect(calls.map(({ question }) => question)).toEqual([
      "Bad question",
      "Good question",
    ]);
    await call(1).answer(GENERATED.answer, GENERATED);
    expect(items()).toHaveLength(4);
    expect(items()[3]).toHaveTextContent(GENERATED.answer);
  });

  const BLANK: [string, string][] = [
    ["empty", ""],
    ["spaces", "   "],
    ["a tab", "\t"],
    ["newlines", "\n\n"],
    ["mixed whitespace", " \t\n \u00a0\n"],
  ];

  it.each(BLANK)(
    "returns unchanged if the box holds only: %s",
    async (_name, draft) => {
      const { calls, call } = setUp();
      const question = "  Bad\nquestion ";
      ask(question);
      type(draft);
      await call(0).fail(new AnswerError("question_too_long"));

      expect(input()).toHaveValue(question);
      // Only given back: not sent again, and not added to the conversation.
      await act(() => new Promise((resolve) => setTimeout(resolve, 50)));
      expect(calls).toHaveLength(1);
      expect(items()).toHaveLength(2);
    },
  );

  it.each(["Another", "  Another\n\tone ", "a", "?"])(
    "leaves a question begun in the meantime exactly as it is: %j",
    async (draft) => {
      const { calls, call } = setUp();
      ask("Bad question");
      type(draft);
      await call(0).fail(new AnswerError("question_too_long"));

      expect(input()).toHaveValue(draft);
      expect(calls).toHaveLength(1);
      expect(items()).toHaveLength(2);
    },
  );
});

it.each(
  (Object.keys(FAILURE_MESSAGES) as FailureReason[]).filter(
    (reason) => !reason.startsWith("question_"),
  ),
)(
  "offers to try again after %s, leaving the question box empty",
  async (reason) => {
    const { calls, call } = setUp();
    ask("Question");
    await call(0).fail(
      new AnswerError(reason, { cause: new Error("INTERNAL") }),
    );

    expect(items()[1]).toHaveTextContent(FAILURE_MESSAGES[reason]);
    expect(document.body).not.toHaveTextContent("INTERNAL");
    expect(status().textContent).toBe("The request failed. You can try again.");
    expect(retry()).not.toBeNull();
    expect(input()).toHaveValue("");
    expect(calls).toHaveLength(1);
  },
);

it.each(["", " \n", "Another"])(
  "leaves the draft %j alone after a failure that is not a 422",
  async (draft) => {
    const { call } = setUp();
    ask("Question");
    type(draft);
    await call(0).fail(new AnswerError("unreachable"));

    expect(input()).toHaveValue(draft);
    expect(retry()).not.toBeNull();
  },
);
