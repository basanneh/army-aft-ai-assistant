import type { AssistantMessage as AssistantMessageModel } from "../../chat/messages.ts";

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
  return (
    <div className="rounded-lg border border-neutral-300 bg-white px-4 py-3">
      <p className="text-sm font-semibold text-brand-800">
        {message.demonstration
          ? "Demonstration, not Army guidance"
          : "Assistant"}
      </p>
      <Body message={message} />
      {(message.status === "failed" || message.status === "cancelled") && (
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

function Body({ message }: { message: AssistantMessageModel }) {
  switch (message.status) {
    case "pending":
      return <p className="mt-1 text-neutral-600">Waiting for a reply…</p>;
    case "complete":
      // React escapes the text, so any HTML in it is shown, not interpreted.
      return (
        <p className="mt-1 wrap-anywhere whitespace-pre-wrap">{message.text}</p>
      );
    case "failed":
      return (
        <p className="mt-1 text-red-800">
          Something went wrong and there is no reply to this question.
        </p>
      );
    case "cancelled":
      return (
        <p className="mt-1 text-neutral-600">This request was cancelled.</p>
      );
  }
}
