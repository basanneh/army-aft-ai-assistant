import type { AnswerService } from "./answerService.ts";
import { AnswerError } from "./failures.ts";

/** Asking exactly this makes the demonstration fail, to show the error state. */
export const DEMO_ERROR_QUESTION = "/demo-error";

export const DEMO_ANSWER = `This is a simulated reply. Your question was not sent anywhere, and no publication was searched.

The assistant itself answers from ATP 7-22.02, but this reply contains nothing from it.`;

/**
 * A stand-in for the API. It contacts nothing and states no Army guidance.
 *
 * The application never uses it by itself, not even when the API fails. Pass it
 * to `App` explicitly to work on the interface without a backend.
 */
export function createDemoAnswerService(delayMs = 1200): AnswerService {
  return {
    demonstration: true,
    ask: (question, signal) =>
      new Promise((resolve, reject) => {
        signal.throwIfAborted();
        const timer = setTimeout(() => {
          signal.removeEventListener("abort", onAbort);
          if (question === DEMO_ERROR_QUESTION) {
            reject(new AnswerError("unknown"));
          } else {
            resolve({ text: DEMO_ANSWER, response: null });
          }
        }, delayMs);
        const onAbort = () => {
          clearTimeout(timer);
          reject(new DOMException("Cancelled", "AbortError"));
        };
        signal.addEventListener("abort", onAbort, { once: true });
      }),
  };
}
