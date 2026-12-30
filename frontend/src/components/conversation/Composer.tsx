import { type KeyboardEvent, useRef, useState } from "react";
import type { AssistantMessage } from "../../chat/messages.ts";
import {
  checkQuestion,
  countCharacters,
  MAX_QUESTION_CHARS,
  type QuestionProblem,
} from "../../chat/question.ts";

interface ComposerProps {
  draft: string;
  onDraftChange: (draft: string) => void;
  onSend: () => void;
  pending: boolean;
  /** The assistant message that changed last, announced to screen readers. */
  active: AssistantMessage | null;
  /** Whether replies are simulated. */
  demonstration: boolean;
}

const LIMIT = MAX_QUESTION_CHARS.toLocaleString("en-US");

const PROBLEMS: Record<QuestionProblem, string> = {
  blank: "Enter a question.",
  too_long: `Shorten your question to ${LIMIT} characters or fewer.`,
  invalid_characters:
    "Your question contains characters that cannot be sent. Remove them and try again.",
};

function statusText(active: AssistantMessage | null): string {
  switch (active?.status) {
    case undefined:
      return "Enter sends. Shift+Enter adds a line.";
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

/** Enter sends, unless it adds a line or belongs to an input method (IME). */
function isSendKey(event: KeyboardEvent): boolean {
  return (
    event.key === "Enter" &&
    !event.shiftKey &&
    !event.nativeEvent.isComposing &&
    // Safari ends the composition before this event, so isComposing is already
    // false; 229 is then the only sign that the key belonged to the IME.
    // eslint-disable-next-line @typescript-eslint/no-deprecated
    event.keyCode !== 229
  );
}

export function Composer({
  draft,
  onDraftChange,
  onSend,
  pending,
  active,
  demonstration,
}: ComposerProps) {
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const [attempted, setAttempted] = useState(false);

  const problem = checkQuestion(draft);
  // An empty box is a mistake only once the user tries to send it.
  const shownProblem = problem === "blank" && !attempted ? null : problem;
  const length = countCharacters(draft);

  function submit() {
    inputRef.current?.focus();
    if (pending) return;
    setAttempted(problem !== null);
    if (problem === null) onSend();
  }

  return (
    <form
      aria-label="Ask a question"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <label
        htmlFor="question"
        className="block text-sm font-medium text-neutral-800"
      >
        Your question
      </label>
      <div className="mt-2 flex items-end gap-2">
        <textarea
          ref={inputRef}
          id="question"
          name="question"
          rows={1}
          value={draft}
          autoComplete="off"
          enterKeyHint="send"
          aria-invalid={shownProblem !== null}
          aria-describedby={
            shownProblem === null
              ? "question-notice"
              : "question-problem question-notice"
          }
          onChange={(event) => {
            setAttempted(false);
            onDraftChange(event.target.value);
          }}
          onKeyDown={(event) => {
            if (!isSendKey(event)) return;
            event.preventDefault();
            // Holding the key down must not send again.
            if (!event.repeat) submit();
          }}
          className="field-sizing-content max-h-32 min-h-11 min-w-0 flex-1 resize-none rounded-md border border-neutral-500 bg-white px-3 py-2 aria-invalid:border-red-700"
        />
        <button
          type="submit"
          // Not `disabled`, which would drop keyboard focus.
          aria-disabled={pending}
          className="min-h-11 rounded-md bg-brand-800 px-5 font-medium text-white hover:bg-brand-700 aria-disabled:bg-neutral-200 aria-disabled:text-neutral-600"
        >
          Ask
        </button>
      </div>
      <p
        id="question-problem"
        role="alert"
        className="mt-2 text-sm font-medium text-red-800 empty:hidden"
      >
        {shownProblem !== null && PROBLEMS[shownProblem]}
      </p>
      <div className="mt-2 flex justify-between gap-4 text-sm text-neutral-600">
        <p role="status">{statusText(active)}</p>
        {length > MAX_QUESTION_CHARS * 0.8 && (
          <p className="shrink-0 tabular-nums">
            {length.toLocaleString("en-US")} / {LIMIT}
          </p>
        )}
      </div>
      <p id="question-notice" className="text-sm text-neutral-600">
        {demonstration && "Replies are simulated, not Army guidance."}
      </p>
    </form>
  );
}
