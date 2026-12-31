import type { AskResponse, Citation } from "../api/types.ts";
import { isBlank } from "./question.ts";

/** Shown where the API has no value. Nothing is ever filled in. */
export const NOT_RECORDED = "Not recorded";

/**
 * Where each character of `text` starts as a string index, then the length.
 *
 * The API counts Unicode code points, as Python does. JavaScript strings count
 * UTF-16 units, of which an emoji such as 😀 has two.
 */
export function stringIndexes(text: string): number[] {
  const indexes = [0];
  let index = 0;
  for (const character of text) {
    index += character.length;
    indexes.push(index);
  }
  return indexes;
}

export interface AnswerPart {
  /** Part of the answer, unchanged. Untrusted, so always plain text. */
  text: string;
  /** Set if this is a marker for one of the response's citations. */
  sourceId: number | null;
  /** The start in the answer: unique, so it identifies a repeated marker. */
  start: number;
}

/**
 * Splits an answer at the markers that name one of its citations. Joined, the
 * parts are exactly the answer. Unavailable and malformed markers stay in the
 * surrounding text, because there is nothing to open for them.
 */
export function splitAnswer({ answer, citations }: AskResponse): AnswerPart[] {
  const indexes = stringIndexes(answer);
  const markers = citations
    .flatMap(({ source_id: sourceId, answer_spans: spans }) =>
      spans.map((span) => ({
        sourceId,
        start: indexes[span.start] ?? answer.length,
        end: indexes[span.end] ?? answer.length,
      })),
    )
    .sort((a, b) => a.start - b.start);

  const parts: AnswerPart[] = [];
  let position = 0;
  const addText = (end: number) => {
    if (end <= position) return;
    const text = answer.slice(position, end);
    parts.push({ text, sourceId: null, start: position });
  };
  for (const { sourceId, start, end } of markers) {
    addText(start);
    parts.push({ text: answer.slice(start, end), sourceId, start });
    position = end;
  }
  addText(answer.length);
  return parts;
}

/** A recorded value, or a statement that there is none. */
export function orNotRecorded(value: string | null): string {
  return value === null || isBlank(value) ? NOT_RECORDED : value;
}

export function describePublication({
  publication_number: number,
  publication_title: title,
}: Citation): string {
  const known = [number, title].filter(
    (value) => value !== null && !isBlank(value),
  );
  return known.length === 0 ? NOT_RECORDED : known.join(", ");
}

export function describeChapter({ chapter }: Citation): string {
  if (chapter === null) return NOT_RECORDED;
  const { number, title } = chapter;
  return title === null || isBlank(title)
    ? `${String(number)} (title not recorded)`
    : `${String(number)}, ${title}`;
}

/** One line for each page. Printed and PDF page numbers differ. */
export function describePages({
  pages,
  page_labels: labels,
}: Citation): string[] {
  if (pages.length === 0) return [NOT_RECORDED];
  return pages.map((page) => {
    const label = labels.find((l) => l.page_number === page)?.label ?? "";
    return isBlank(label)
      ? `PDF page ${String(page)} (no printed page number recorded)`
      : `Printed page ${label} (PDF page ${String(page)})`;
  });
}

export function describePositions({ source_spans: spans }: Citation): string[] {
  if (spans.length === 0) return [NOT_RECORDED];
  return spans.map(
    ({ page_number: page, start, end }) =>
      `PDF page ${String(page)}: ${String(start)} to ${String(end)}`,
  );
}

/** What the recorded level means (AFT-013). Neither one is a check of the PDF. */
export function describeVerification({ verification }: Citation): string {
  switch (verification) {
    case "chunked-source":
      return "Matched the processed file it was made from. Not compared with the PDF.";
    case "standalone":
      return "Consistent in itself. Not compared with the file it was made from, or with the PDF.";
    default:
      return isBlank(verification)
        ? NOT_RECORDED
        : `Recorded as “${verification}”.`;
  }
}

export function describeFingerprint({
  pdf_fingerprint_verified: verified,
}: Citation): string {
  return verified
    ? "Matched the fingerprint recorded when its text was extracted."
    : "Not confirmed against a fingerprint recorded when its text was extracted.";
}

const list = new Intl.ListFormat("en-US");

/** What the user should know about references that lead nowhere. */
export function citationNotices(response: AskResponse): string[] {
  if (response.citation_status === "missing_references") {
    return ["This reply does not reference any source."];
  }
  const notices: string[] = [];
  const unavailable = response.unresolved_references.map(
    ({ source_id: id }) => `Source ${String(id)}`,
  );
  if (unavailable.length > 0) {
    notices.push(
      `${list.format(unavailable)} ${unavailable.length === 1 ? "was" : "were"} not among the passages given to the AI model, so there is nothing to show for ${unavailable.length === 1 ? "it" : "them"}.`,
    );
  }
  const malformed = response.malformed_references.length;
  if (malformed > 0) {
    notices.push(
      malformed === 1
        ? "One source reference in this reply could not be read."
        : `${String(malformed)} source references in this reply could not be read.`,
    );
  }
  return notices;
}
