import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GENERATED } from "../test/askResponses.ts";
import { AnswerError } from "../chat/failures.ts";
import { ASK_URL, askQuestion, REQUEST_TIMEOUT_MS } from "./client.ts";

const fetchMock = vi.fn<typeof fetch>();
const never = new AbortController().signal;

function reply(status: number, body: unknown, type = "application/json") {
  fetchMock.mockImplementation(() =>
    Promise.resolve(
      new Response(typeof body === "string" ? body : JSON.stringify(body), {
        status,
        headers: { "Content-Type": type },
      }),
    ),
  );
}

const envelope = (code: string, details: unknown[] = []) => ({
  error: { code, message: "SERVER TEXT", request_id: "0", details },
});

/** Behaves like a request that gets no reply until it is aborted. */
function hang() {
  fetchMock.mockImplementation(
    (_url, init) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      }),
  );
}

/** Sends the headers, then nothing more until it is aborted. */
function hangInBody() {
  fetchMock.mockImplementation((_url, init) =>
    Promise.resolve(
      new Response(
        new ReadableStream({
          start: (controller) => {
            init?.signal?.addEventListener("abort", () => {
              controller.error(new DOMException("Aborted", "AbortError"));
            });
          },
        }),
      ),
    ),
  );
}

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it("sends only the question, unchanged, to the page's own origin", async () => {
  reply(200, GENERATED);
  const question = "  Two\nlines “quoted” 😀 ";

  await expect(askQuestion(question, never)).resolves.toEqual(GENERATED);

  expect(fetchMock).toHaveBeenCalledOnce();
  const [url, init] = fetchMock.mock.calls[0] ?? [];
  expect(url).toBe("/api/v1/ask");
  expect(ASK_URL).toBe("/api/v1/ask");
  expect(init).toMatchObject({ method: "POST", credentials: "omit" });
  expect(init?.headers).toEqual({
    "Content-Type": "application/json",
    Accept: "application/json",
  });
  expect(JSON.parse(init?.body as string)).toEqual({ question });
});

describe("failures", () => {
  const question = (code: string) => [{ field: "question", code }];
  it.each([
    [
      422,
      envelope("invalid_request", question("too_long")),
      "question_too_long",
    ],
    [
      422,
      envelope("invalid_request", question("invalid_characters")),
      "question_characters",
    ],
    [422, envelope("invalid_request", question("blank")), "question_rejected"],
    [
      422,
      envelope("invalid_request", [{ field: "body", code: "malformed_json" }]),
      "question_rejected",
    ],
    [500, envelope("internal_error"), "service_error"],
    [500, envelope("server_misconfigured"), "service_error"],
    [502, envelope("provider_error"), "model_error"],
    [503, envelope("server_busy"), "busy"],
    [503, envelope("retrieval_unavailable"), "search_unavailable"],
    [503, envelope("provider_unavailable"), "model_unavailable"],
    [504, envelope("provider_timeout"), "model_timeout"],
    [404, envelope("not_found"), "service_error"],
    [405, envelope("method_not_allowed"), "service_error"],
    [413, envelope("http_error"), "service_error"],
    // Not from the API: for example a proxy that cannot reach it.
    [422, { detail: "x" }, "question_rejected"],
    [404, "<html>", "service_error"],
    [500, "", "unreachable"],
    [502, "", "unreachable"],
    [503, "<html>", "unreachable"],
    [504, "<html>", "timeout"],
    [500, envelope("provider_error"), "unreachable"],
    // Successful, but not an answer.
    [200, "{", "invalid_response"],
    [200, "", "invalid_response"],
    [200, "<!doctype html>", "invalid_response"],
    [200, {}, "invalid_response"],
    [200, { ...GENERATED, citations: null }, "invalid_response"],
    [200, envelope("internal_error"), "invalid_response"],
    [202, GENERATED, "service_error"],
  ])("HTTP %i %j is %s, once", async (status, body, reason) => {
    reply(status, body);
    const error: unknown = await askQuestion("Q", never).catch(
      (e: unknown) => e,
    );
    expect(error).toBeInstanceOf(AnswerError);
    expect(error).toMatchObject({ reason, message: reason });
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it("reports a network failure, once", async () => {
    fetchMock.mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(askQuestion("Q", never)).rejects.toMatchObject({
      reason: "unreachable",
    });
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it("reports a connection lost during the body", async () => {
    fetchMock.mockResolvedValue(
      new Response(
        new ReadableStream({
          start: (controller) => {
            controller.error(new TypeError("network error"));
          },
        }),
      ),
    );
    await expect(askQuestion("Q", never)).rejects.toMatchObject({
      reason: "unreachable",
    });
  });
});

describe.each([
  ["before the headers", hang],
  ["before the body", hangInBody],
])("no reply %s", (_name, start) => {
  it("times out after 60 seconds, and does not ask again", async () => {
    vi.useFakeTimers();
    start();
    const settled = vi.fn();
    const result = askQuestion("Q", never).catch((error: unknown) => {
      settled(error);
    });

    await vi.advanceTimersByTimeAsync(REQUEST_TIMEOUT_MS - 1);
    expect(settled).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    await result;

    expect(REQUEST_TIMEOUT_MS).toBe(60_000);
    expect(settled).toHaveBeenCalledWith(
      expect.objectContaining({ reason: "timeout" }),
    );
    await vi.advanceTimersByTimeAsync(REQUEST_TIMEOUT_MS * 5);
    expect(fetchMock).toHaveBeenCalledOnce();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("aborts the request when cancelled, which is not a failure", async () => {
    vi.useFakeTimers();
    start();
    const controller = new AbortController();
    const result = askQuestion("Q", controller.signal).catch(
      (error: unknown) => error,
    );
    await vi.advanceTimersByTimeAsync(10);
    controller.abort();

    const error = await result;
    expect(error).not.toBeInstanceOf(AnswerError);
    expect(error).toMatchObject({ name: "AbortError" });
    expect(fetchMock.mock.calls[0]?.[1]?.signal?.aborted).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });
});

it("sends nothing if already cancelled", async () => {
  await expect(askQuestion("Q", AbortSignal.abort())).rejects.toMatchObject({
    name: "AbortError",
  });
  expect(fetchMock).not.toHaveBeenCalled();
});

it("leaves no timer after an answer", async () => {
  vi.useFakeTimers();
  reply(200, GENERATED);
  await askQuestion("Q", never);
  expect(vi.getTimerCount()).toBe(0);
});
