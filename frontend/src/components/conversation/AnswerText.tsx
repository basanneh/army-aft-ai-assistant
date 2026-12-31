import type { AnswerPart } from "../../chat/citations.ts";

interface AnswerTextProps {
  parts: readonly AnswerPart[];
  /** The user chose a reference. `button` is where to return to. */
  onOpenSource: (sourceId: number, button: HTMLButtonElement) => void;
  /** Called with the first reference to each source. Returns its cleanup. */
  firstReferenceRef: (
    sourceId: number,
    button: HTMLButtonElement,
  ) => () => void;
}

/** An answer whose source markers open their source. Otherwise plain text. */
export function AnswerText({
  parts,
  onOpenSource,
  firstReferenceRef,
}: AnswerTextProps) {
  return (
    // React escapes the text, so any HTML in it is shown, not interpreted.
    <p className="mt-1 wrap-anywhere whitespace-pre-wrap">
      {parts.map(({ text, sourceId, start }, index) =>
        sourceId === null ? (
          text
        ) : (
          <button
            // Not a link: that would change the URL hash, which selects a view.
            key={start}
            type="button"
            ref={
              parts.findIndex((part) => part.sourceId === sourceId) === index
                ? (button: HTMLButtonElement) =>
                    firstReferenceRef(sourceId, button)
                : undefined
            }
            onClick={(event) => {
              onOpenSource(sourceId, event.currentTarget);
            }}
            className="cursor-pointer rounded-sm font-medium text-brand-700 underline underline-offset-2 select-text hover:bg-brand-100"
          >
            {text}
          </button>
        ),
      )}
    </p>
  );
}
