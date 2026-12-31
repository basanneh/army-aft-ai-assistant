import type { AnswerService } from "./answerService.ts";

/** Asking exactly this makes the demonstration fail, to show the error state. */
export const DEMO_ERROR_QUESTION = "/demo-error";

export const DEMO_ANSWER = `This is a simulated reply. Your question was not sent anywhere, and no publication was searched.

When the assistant is connected, an answer based on ATP 7-22.02 will appear here.`;

/** A stand-in for the API. It contacts nothing and states no Army guidance. */
export function createDemoAnswerService(delayMs = 1200): AnswerService {
  return {
    demonstration: true,
    ask: (question, signal) =>
      new Promise((resolve, reject) => {
        signal.throwIfAborted();
        const timer = setTimeout(() => {
          signal.removeEventListener("abort", onAbort);
          if (question === DEMO_ERROR_QUESTION) {
            reject(new Error("Simulated failure"));
          } else {
            resolve({ text: DEMO_ANSWER });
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
