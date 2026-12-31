/** Why there is no reply. A fixed set: servers' own texts are never shown. */
export type FailureReason =
  | "question_too_long"
  | "question_characters"
  | "question_rejected"
  | "busy"
  | "search_unavailable"
  | "model_unavailable"
  | "model_timeout"
  | "model_error"
  | "service_error"
  | "timeout"
  | "unreachable"
  | "invalid_response"
  | "unknown";

/** A failure with a known reason. `cause` is for debugging, never for display. */
export class AnswerError extends Error {
  readonly reason: FailureReason;

  constructor(reason: FailureReason, options?: ErrorOptions) {
    super(reason, options);
    this.name = "AnswerError";
    this.reason = reason;
  }
}

export const FAILURE_MESSAGES: Record<FailureReason, string> = {
  question_too_long:
    "This question is too long to search with, even if it is within the character limit. Shorten it and ask again.",
  question_characters:
    "This question contains characters that cannot be used. Remove them and ask again.",
  question_rejected: "This question was not accepted. Change it and ask again.",
  busy: "The assistant is busy with other questions. Try again in a moment.",
  search_unavailable:
    "The publication cannot be searched right now. Try again later.",
  model_unavailable:
    "The language model is not available right now. Try again later.",
  model_timeout: "The language model took too long to answer.",
  model_error: "The language model returned a response that cannot be used.",
  service_error:
    "The assistant has a problem and could not answer. If it keeps happening, it needs to be fixed on the server.",
  timeout:
    "The assistant took too long to respond. The server may still be working on this question.",
  unreachable:
    "The assistant could not be reached. Check your connection and try again.",
  invalid_response:
    "The assistant sent a response that cannot be read, so it is not shown.",
  unknown: "Something went wrong and there is no reply to this question.",
};

/** The question itself is the problem: sending it again would fail again. */
export function needsNewQuestion(reason: FailureReason): boolean {
  return (
    reason === "question_too_long" ||
    reason === "question_characters" ||
    reason === "question_rejected"
  );
}
