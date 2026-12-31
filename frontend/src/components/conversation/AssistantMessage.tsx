import type { AssistantMessage as AssistantMessageModel } from "../../chat/messages.ts";
import { describeOutcome } from "../../chat/outcomes.ts";
import { CitedReply } from "./CitedReply.tsx";

interface AssistantMessageProps {
  message: AssistantMessageModel;
  /** Another request is pending, so this one cannot be retried yet. */
  retryBlocked: boolean;
  onRetry: () => void;
}

export function AssistantMessage({
  message,
  retryBlocked,
  onRetry,
}: AssistantMessageProps) {
  const { text, notice, tone, canRetry } = describeOutcome(message);
  // Only a finished answer has been checked for references.
  const cited =
    message.status === "complete" &&
    message.response?.rag_status === "generated"
      ? message.response
      : null;
  return (
    <div className="rounded-lg border border-neutral-300 bg-white px-4 py-3">
      <p className="text-sm font-semibold text-brand-800">
        {message.demonstration
          ? "Demonstration, not Army guidance"
          : "Assistant"}
      </p>
      {cited !== null && <CitedReply message={message} response={cited} />}
      {cited === null && text !== null && (
        // React escapes the text, so any HTML in it is shown, not interpreted.
        <p className="mt-1 wrap-anywhere whitespace-pre-wrap">{text}</p>
      )}
      {notice !== null && (
        <p
          className={`mt-1 ${tone === "error" ? "text-red-800" : "text-neutral-600"}`}
        >
          {notice}
        </p>
      )}
      {canRetry && (
        <button
          type="button"
          // Not `disabled`, which would drop keyboard focus.
          aria-disabled={retryBlocked}
          onClick={() => {
            if (!retryBlocked) onRetry();
          }}
          className="mt-3 min-h-11 rounded-md border border-brand-700 px-4 font-medium text-brand-900 hover:bg-brand-50 aria-disabled:border-neutral-300 aria-disabled:bg-neutral-100 aria-disabled:text-neutral-600"
        >
          Try again
        </button>
      )}
    </div>
  );
}
