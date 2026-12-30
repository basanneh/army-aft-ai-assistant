export interface Answer {
  /** Plain text. It is never interpreted as HTML or Markdown. */
  text: string;
}

/**
 * Answers one question. Earlier messages are deliberately not passed: the API
 * answers each question on its own and has no conversation memory.
 */
export interface AnswerService {
  /** True if answers are simulated. The interface then labels every one. */
  readonly demonstration: boolean;
  /** Rejects if no answer could be produced. `signal` aborts on cancellation. */
  ask(question: string, signal: AbortSignal): Promise<Answer>;
}
