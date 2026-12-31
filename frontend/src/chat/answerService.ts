import type { AskResponse } from "../api/types.ts";

export interface Answer {
  /** Plain text. It is never interpreted as HTML or Markdown. */
  text: string;
  /** The API's validated response, whole. Null if the API was not asked. */
  response: AskResponse | null;
}

/**
 * Answers one question. Earlier messages are deliberately not passed: the API
 * answers each question on its own and has no conversation memory.
 */
export interface AnswerService {
  /** True if answers are simulated. The interface then labels every one. */
  readonly demonstration: boolean;
  /**
   * Rejects if the request failed, with an `AnswerError` if the reason is known.
   * `signal` aborts on cancellation.
   */
  ask(question: string, signal: AbortSignal): Promise<Answer>;
}
