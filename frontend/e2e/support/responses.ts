import { parseAskResponse } from "../../src/api/parse.ts";
import type {
  AnswerSpan,
  AskResponse,
  Citation,
  ErrorCode,
  ErrorDetail,
} from "../../src/api/types.ts";
import { CITATION, GENERATED } from "../../src/test/askResponses.ts";

export {
  CONTEXT_BUDGET_EXHAUSTED,
  EMPTY_OUTPUT,
  INCOMPLETE,
  INSUFFICIENT_EVIDENCE,
} from "../../src/test/askResponses.ts";

/**
 * A generated answer, with the citation data the API would send for its
 * `[Source N]` markers. `sources` are the ones the model was given. The text is
 * a placeholder, never guidance. Checked by the application's own parser, so a
 * mistake here is an error, not a strange test result.
 */
export function generated(
  answer: string,
  {
    sources = [1, 2],
    metadata = {},
  }: { sources?: number[]; metadata?: Partial<Citation> } = {},
): AskResponse {
  const resolved = new Map<number, AnswerSpan[]>();
  const unresolved = new Map<number, AnswerSpan[]>();
  const zeros: AnswerSpan[] = [];
  for (const { 0: marker, 1: digits, index } of answer.matchAll(
    /\[Source (\d+)\]/g,
  )) {
    // The API counts code points; a match's index counts UTF-16 units.
    const start = Array.from(answer.slice(0, index)).length;
    const span = { start, end: start + marker.length };
    const id = Number(digits);
    if (id === 0) {
      zeros.push(span);
      continue;
    }
    const group = sources.includes(id) ? resolved : unresolved;
    group.set(id, [...(group.get(id) ?? []), span]);
  }
  const invalid = unresolved.size > 0 || zeros.length > 0;
  return parseAskResponse({
    ...GENERATED,
    answer,
    citation_status: invalid
      ? "invalid_references"
      : resolved.size > 0
        ? "resolved"
        : "missing_references",
    citations: Array.from(resolved, ([id, spans]) => ({
      ...CITATION,
      ...metadata,
      source_id: id,
      chunk: { ...CITATION.chunk, chunk_id: `passage-${String(id)}` },
      answer_spans: spans,
    })),
    unresolved_references: Array.from(unresolved, ([id, spans]) => ({
      source_id: id,
      answer_spans: spans,
    })),
    malformed_references: zeros.map((span) => ({
      reason: "zero",
      answer_span: span,
    })),
  });
}

/** Must never be shown: only the application's own messages may be. */
export const SERVER_TEXT = "Server's own words, not for users";

export function errorBody(code: ErrorCode, details: ErrorDetail[] = []) {
  return {
    error: { code, message: SERVER_TEXT, request_id: "request-1", details },
  };
}
