import type { AssistantMessage } from "./messages.ts";

/** What happened last, in one short sentence. Never the reply itself. */
export function describeStatus(active: AssistantMessage | null): string {
  switch (active?.status) {
    case undefined:
      return "";
    case "pending":
      return "Waiting for a reply…";
    case "complete":
      return active.demonstration
        ? "Demonstration reply received."
        : "Reply received.";
    case "failed":
      return "The request failed. You can try again.";
    case "cancelled":
      return "The request was cancelled.";
  }
}
