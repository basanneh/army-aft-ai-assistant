import { type ReactNode, useId } from "react";
import type { Citation } from "../../api/types.ts";
import {
  describeChapter,
  describeFingerprint,
  describePages,
  describePositions,
  describePublication,
  describeVerification,
  orNotRecorded,
} from "../../chat/citations.ts";

interface SourceListProps {
  citations: readonly Citation[];
  cardRef: (sourceId: number, card: HTMLElement) => () => void;
  /** Return to the reference that opened this source. */
  onBack: (sourceId: number) => void;
}

/** The sources of one answer, in the API's order and with its numbers. */
export function SourceList({ citations, cardRef, onBack }: SourceListProps) {
  const id = useId();
  return (
    <div className="mt-4 border-t border-neutral-200 pt-3">
      <p id={id} className="font-semibold text-brand-800">
        Sources for this reply
      </p>
      <p className="mt-1 text-sm text-neutral-600">
        These passages were given to the AI model. A reference does not show
        that a passage supports the statement, or that the statement is correct.
      </p>
      <ul aria-labelledby={id} className="mt-3 space-y-3">
        {citations.map((citation) => (
          <li key={citation.source_id}>
            <SourceCard citation={citation} cardRef={cardRef} onBack={onBack} />
          </li>
        ))}
      </ul>
    </div>
  );
}

function SourceCard({
  citation,
  cardRef,
  onBack,
}: { citation: Citation } & Omit<SourceListProps, "citations">) {
  const headingId = useId();
  const { source_id: sourceId, chunk } = citation;
  const count = citation.answer_spans.length;
  return (
    <div
      ref={(card: HTMLDivElement) => cardRef(sourceId, card)}
      role="group"
      aria-labelledby={headingId}
      // Focused by a reference. Not a tab stop: its controls are.
      tabIndex={-1}
      // `focus`, not `focus-visible`: after a click, too, it shows which card.
      className="scroll-my-4 rounded-md border border-neutral-300 px-3 py-3 focus:outline-2 focus:outline-offset-2 focus:outline-brand-600"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-x-4">
        <p id={headingId} className="font-semibold text-brand-900">
          Source {sourceId}
        </p>
        <p className="text-sm text-neutral-600">
          Referenced {count === 1 ? "once" : `${String(count)} times`}
        </p>
      </div>
      <dl className="mt-1 text-sm">
        <Field name="Publication">{describePublication(citation)}</Field>
        <Field name="Chapter">{describeChapter(citation)}</Field>
        <Field name="Pages">
          <Lines lines={describePages(citation)} />
        </Field>
      </dl>
      <details className="mt-1 text-sm">
        <summary
          aria-describedby={headingId}
          className="min-h-11 w-fit cursor-pointer py-3 font-medium text-brand-800"
        >
          Technical details
        </summary>
        <dl>
          <Field name="Stored text">{describeVerification(citation)}</Field>
          <Field name="PDF file">{describeFingerprint(citation)}</Field>
          <Field name="Document">{orNotRecorded(chunk.document_id)}</Field>
          <Field name="Edition">{orNotRecorded(chunk.edition_id)}</Field>
          <Field name="Passage">{orNotRecorded(chunk.chunk_id)}</Field>
          <Field name="Passage set">{String(chunk.chunk_set_id)}</Field>
          <Field name="Position in stored page text">
            <Lines lines={describePositions(citation)} />
          </Field>
        </dl>
      </details>
      <button
        type="button"
        aria-describedby={headingId}
        onClick={() => {
          onBack(sourceId);
        }}
        className="mt-1 min-h-11 rounded-md border border-brand-700 px-3 text-sm font-medium text-brand-900 hover:bg-brand-50"
      >
        Back to answer
      </button>
    </div>
  );
}

/** Metadata comes from documents: untrusted, so always plain text. */
function Field({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div className="grid gap-x-4 py-1 sm:grid-cols-[8rem_1fr]">
      <dt className="text-neutral-600">{name}</dt>
      <dd className="wrap-anywhere text-neutral-900">{children}</dd>
    </div>
  );
}

function Lines({ lines }: { lines: readonly string[] }) {
  return lines.map((line, index) => (
    <span key={index} className="block">
      {line}
    </span>
  ));
}
