import type { AnswerPart } from "../../chat/citations.ts";

interface AnswerTextProps {
  parts: readonly AnswerPart[];
  /** The user chose the reference that starts at `start` in the answer. */
  onOpenSource: (sourceId: number, start: number) => void;
  /** Called with each reference. Returns its cleanup. */
  referenceRef: (start: number, button: HTMLButtonElement) => () => void;
}

/** An answer whose source markers open their source. Otherwise plain text. */
export function AnswerText({
  parts,
  onOpenSource,
  referenceRef,
}: AnswerTextProps) {
  return (
    // React escapes the text, so any HTML in it is shown, not interpreted.
    <p className="mt-1 wrap-anywhere whitespace-pre-wrap">
      {parts.map(({ text, sourceId, start }) =>
        sourceId === null ? (
          text
        ) : (
          <button
            // Not a link: that would change the URL hash, which selects a view.
            key={start}
            type="button"
            ref={(button: HTMLButtonElement) => referenceRef(start, button)}
            onClick={() => {
              onOpenSource(sourceId, start);
            }}
            // `focus`, not `focus-visible`: "Back to answer" returns here, and
            // after a click, too, it must show which reference was used.
            className="cursor-pointer rounded-sm font-medium text-brand-700 underline underline-offset-2 select-text hover:bg-brand-100 focus:outline-2 focus:outline-offset-2 focus:outline-brand-600"
          >
            {text}
          </button>
        ),
      )}
    </p>
  );
}
