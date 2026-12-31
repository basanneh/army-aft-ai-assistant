/**
 * The API's public contract (AFT-024, `backend/api/schemas.py`), with its own
 * field names. `null` means the API has no value: show it as missing, never
 * fill it in.
 */

export const RAG_STATUSES = [
  "generated",
  "incomplete",
  "empty_output",
  "insufficient_evidence",
  "context_budget_exhausted",
] as const;
export type RagStatus = (typeof RAG_STATUSES)[number];

export const CITATION_STATUSES = [
  "resolved",
  "invalid_references",
  "missing_references",
  "not_applicable",
] as const;
export type CitationStatus = (typeof CITATION_STATUSES)[number];

export const FINISH_REASONS = ["stop", "length", "other"] as const;
export type FinishReason = (typeof FINISH_REASONS)[number];

export const MALFORMED_REASONS = [
  "zero",
  "negative",
  "leading_zero",
  "oversized",
  "non_numeric",
  "unterminated",
  "bad_format",
  "link",
] as const;
export type MalformedReason = (typeof MALFORMED_REASONS)[number];

/**
 * `[start, end)` of a marker in `answer`, in Unicode code points. String
 * indexes count UTF-16 units instead, so slice `Array.from(answer)`.
 */
export interface AnswerSpan {
  readonly start: number;
  readonly end: number;
}

export interface Chunk {
  readonly chunk_id: string;
  readonly chunk_set_id: number;
  readonly document_id: string;
  readonly edition_id: string;
}

export interface Chapter {
  readonly number: number;
  readonly title: string | null;
}

export interface PageLabel {
  /** Physical PDF page. */
  readonly page_number: number;
  /** As printed, for example "5-18". */
  readonly label: string | null;
}

export interface SourceSpan {
  readonly page_number: number;
  readonly start: number;
  readonly end: number;
}

/** A source that was given to the model. Not proof that it supports the text. */
export interface Citation {
  /** N in `[Source N]`. Meaningful only within this response. */
  readonly source_id: number;
  readonly chunk: Chunk;
  readonly publication_number: string | null;
  readonly publication_title: string | null;
  readonly chapter: Chapter | null;
  /** Physical PDF pages. */
  readonly pages: readonly number[];
  readonly page_labels: readonly PageLabel[];
  readonly source_spans: readonly SourceSpan[];
  readonly verification: string;
  readonly pdf_fingerprint_verified: boolean;
  readonly answer_spans: readonly AnswerSpan[];
}

/** A well-formed marker whose number names no supplied source. */
export interface UnresolvedReference {
  readonly source_id: number;
  readonly answer_spans: readonly AnswerSpan[];
}

export interface MalformedReference {
  readonly reason: MalformedReason;
  readonly answer_span: AnswerSpan;
}

export interface Prompt {
  readonly name: string;
  readonly version: string;
}

export interface Usage {
  readonly input_tokens: number;
  readonly output_tokens: number;
  readonly total_tokens: number;
}

export interface Timings {
  readonly retrieval_ms: number;
  readonly context_assembly_ms: number;
  readonly prompt_ms: number | null;
  readonly generation_ms: number | null;
  readonly citation_ms: number;
  readonly total_ms: number;
}

/** A completed pipeline run (HTTP 200). `rag_status` says whether it answered. */
export interface AskResponse {
  readonly answer: string;
  readonly rag_status: RagStatus;
  readonly citation_status: CitationStatus;
  readonly finish_reason: FinishReason | null;
  readonly citations: readonly Citation[];
  readonly unresolved_references: readonly UnresolvedReference[];
  readonly malformed_references: readonly MalformedReference[];
  readonly prompt: Prompt | null;
  readonly provider: string | null;
  readonly model: string | null;
  readonly usage: Usage | null;
  readonly timings: Timings;
}

/** Each error code, with the HTTP status it is sent with. */
export const ERROR_STATUS = {
  invalid_request: 422,
  server_misconfigured: 500,
  internal_error: 500,
  provider_error: 502,
  server_busy: 503,
  retrieval_unavailable: 503,
  provider_unavailable: 503,
  provider_timeout: 504,
  not_found: 404,
  method_not_allowed: 405,
  /** Any other status. */
  http_error: null,
} as const;
export type ErrorCode = keyof typeof ERROR_STATUS;

export const DETAIL_CODES = [
  "missing",
  "not_a_string",
  "blank",
  "too_long",
  "invalid_characters",
  "unexpected_field",
  "malformed_json",
  "other",
] as const;

export interface ErrorDetail {
  readonly field: "question" | "body";
  readonly code: (typeof DETAIL_CODES)[number];
}

export interface ErrorBody {
  readonly code: ErrorCode;
  readonly message: string;
  readonly request_id: string;
  readonly details: readonly ErrorDetail[];
}
