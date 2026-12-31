import { PUBLICATION } from "../publication.ts";
import { FAILURE_MESSAGES, needsNewQuestion } from "./failures.ts";
import type { AssistantMessage } from "./messages.ts";
import { isBlank } from "./question.ts";

/** What to show for an assistant message, and to announce. */
export interface Outcome {
  /** The reply's own text: untrusted, so always plain text. */
  text: string | null;
  /** What the application says about it. */
  notice: string | null;
  tone: "neutral" | "error";
  /** One short sentence about what happened. Never the reply itself. */
  status: string;
  /** Whether asking the same question again could help. */
  canRetry: boolean;
}

const RECEIVED: Outcome = {
  text: null,
  notice: null,
  tone: "neutral",
  status: "Reply received.",
  canRetry: false,
};

const NO_ANSWER: Outcome = {
  ...RECEIVED,
  notice: "The language model did not produce an answer.",
  status: "No answer was produced. You can try again.",
  canRetry: true,
};

function describeReply(
  message: Extract<AssistantMessage, { status: "complete" }>,
): Outcome {
  const { text, response, demonstration } = message;
  // The API reports all of these as successful requests.
  switch (response?.rag_status) {
    case undefined:
    case "generated":
      return {
        ...RECEIVED,
        text,
        status: demonstration
          ? "Demonstration reply received."
          : "Reply received.",
      };
    case "incomplete":
      if (isBlank(text)) return NO_ANSWER;
      return {
        ...RECEIVED,
        text,
        notice:
          "This reply stopped before it was finished. It may leave out something important, and any source references in it were not checked.",
        status: "Incomplete reply received.",
      };
    case "empty_output":
      return NO_ANSWER;
    // For the next two the API's text is a fixed technical sentence.
    case "insufficient_evidence":
      return {
        ...RECEIVED,
        notice: `The search returned no passages to answer from. That does not mean ${PUBLICATION.number} has no answer. Different wording may help.`,
        status: "The search returned no passages.",
      };
    case "context_budget_exhausted":
      return {
        ...RECEIVED,
        notice: `The search found passages, but a size limit on the server left no room for any of them. This is a problem with the assistant, not with your question or ${PUBLICATION.number}. Asking again will not help until the limit is changed.`,
        tone: "error",
        status: "A server limit prevented an answer.",
      };
  }
}

export function describeOutcome(message: AssistantMessage): Outcome {
  switch (message.status) {
    case "pending":
      return {
        ...RECEIVED,
        notice: "Waiting for a reply…",
        status: "Waiting for a reply…",
      };
    case "complete":
      return describeReply(message);
    case "failed": {
      const rejected = needsNewQuestion(message.reason);
      return {
        text: null,
        notice: FAILURE_MESSAGES[message.reason],
        tone: "error",
        status: rejected
          ? "The question was not accepted. You can change it and ask again."
          : "The request failed. You can try again.",
        canRetry: !rejected,
      };
    }
    case "cancelled":
      return {
        ...RECEIVED,
        notice: "This request was cancelled.",
        status: "The request was cancelled.",
        canRetry: true,
      };
  }
}
