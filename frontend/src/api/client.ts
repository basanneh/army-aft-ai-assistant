import { AnswerError, type FailureReason } from "../chat/failures.ts";
import { parseAskResponse, parseErrorBody } from "./parse.ts";
import type { AskResponse, ErrorBody } from "./types.ts";

/** Relative: the page and the API share one origin. See the README. */
export const ASK_URL = "/api/v1/ask";

/**
 * Longer than the API's own limits (5 s to connect to its database, 10 s per
 * statement, 30 s for the language model), so that it normally reports first.
 */
export const REQUEST_TIMEOUT_MS = 60_000;

/** The parsed body, or `undefined` if it is not JSON. */
async function readJson(response: Response): Promise<unknown> {
  const text = await response.text();
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return undefined;
  }
}

function reasonFor({ code, details }: ErrorBody): FailureReason {
  switch (code) {
    case "invalid_request": {
      const question = details.find(({ field }) => field === "question");
      if (question?.code === "too_long") return "question_too_long";
      if (question?.code === "invalid_characters") return "question_characters";
      return "question_rejected";
    }
    case "server_busy":
      return "busy";
    case "retrieval_unavailable":
      return "search_unavailable";
    case "provider_unavailable":
      return "model_unavailable";
    case "provider_timeout":
      return "model_timeout";
    case "provider_error":
      return "model_error";
    default:
      return "service_error";
  }
}

function classifyError(status: number, body: unknown): AnswerError {
  try {
    return new AnswerError(reasonFor(parseErrorBody(body, status)));
  } catch (cause) {
    // Not the API's own error, so something in front of it answered, for
    // example a proxy that cannot reach the API.
    if (status === 422) return new AnswerError("question_rejected", { cause });
    if (status === 504) return new AnswerError("timeout", { cause });
    return new AnswerError(status >= 500 ? "unreachable" : "service_error", {
      cause,
    });
  }
}

/**
 * Sends one question, once. It never retries.
 *
 * Rejects with an {@link AnswerError}, or with `signal`'s reason if the caller
 * aborted. Neither aborting nor the timeout reliably stops the server: it may
 * finish the answer, and be charged for it, although nobody receives it.
 */
export async function askQuestion(
  question: string,
  signal: AbortSignal,
  timeoutMs = REQUEST_TIMEOUT_MS,
): Promise<AskResponse> {
  signal.throwIfAborted();
  const controller = new AbortController();
  const onAbort = () => {
    controller.abort();
  };
  signal.addEventListener("abort", onAbort, { once: true });
  // Runs until the whole body has arrived, not just the headers.
  const timer = setTimeout(() => {
    controller.abort();
  }, timeoutMs);

  try {
    const response = await fetch(ASK_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify({ question }),
      // The API has no login, so it gets no cookies.
      credentials: "omit",
      redirect: "error",
      signal: controller.signal,
    });
    const body = await readJson(response);
    if (response.status !== 200) throw classifyError(response.status, body);
    try {
      return parseAskResponse(body);
    } catch (cause) {
      throw new AnswerError("invalid_response", { cause });
    }
  } catch (error) {
    signal.throwIfAborted();
    if (error instanceof AnswerError) throw error;
    // The caller did not abort, so only the timer can have.
    throw new AnswerError(
      controller.signal.aborted ? "timeout" : "unreachable",
      {
        cause: error,
      },
    );
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", onAbort);
  }
}
