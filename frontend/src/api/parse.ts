import { isBlank } from "../chat/question.ts";
import {
  type AnswerSpan,
  type AskResponse,
  CITATION_STATUSES,
  type CitationStatus,
  DETAIL_CODES,
  ERROR_STATUS,
  type ErrorBody,
  type ErrorCode,
  FINISH_REASONS,
  MALFORMED_REASONS,
  RAG_STATUSES,
  type UnresolvedReference,
} from "./types.ts";

/** Data does not match the contract. Names the place, never the value. */
export class ContractError extends Error {
  constructor(path: string, rule: string) {
    super(`${path}: ${rule}`);
    this.name = "ContractError";
  }
}

/** Returns `value` as a `T`, or throws a {@link ContractError}. */
type Parser<T> = (value: unknown, path: string) => T;

function check(
  condition: boolean,
  path: string,
  rule: string,
): asserts condition {
  if (!condition) throw new ContractError(path, rule);
}

// ------------------------------------------------------------ building blocks

const string: Parser<string> = (value, path) => {
  check(typeof value === "string", path, "must be a string");
  return value;
};

const nonBlank: Parser<string> = (value, path) => {
  const text = string(value, path);
  check(!isBlank(text), path, "must not be blank");
  return text;
};

const boolean: Parser<boolean> = (value, path) => {
  check(typeof value === "boolean", path, "must be a boolean");
  return value;
};

/** A finite duration of zero or more. */
const milliseconds: Parser<number> = (value, path) => {
  check(
    typeof value === "number" && Number.isFinite(value) && value >= 0,
    path,
    "must be a number of 0 or more",
  );
  return value;
};

function integer(min: number, max = Number.MAX_SAFE_INTEGER): Parser<number> {
  return (value, path) => {
    check(
      Number.isSafeInteger(value) &&
        (value as number) >= min &&
        (value as number) <= max,
      path,
      "must be an integer in range",
    );
    return value as number;
  };
}

function oneOf<const T extends string>(allowed: readonly T[]): Parser<T> {
  return (value, path) => {
    const found = allowed.find((candidate) => candidate === value);
    check(found !== undefined, path, "must be a known value");
    return found;
  };
}

function nullable<T>(parser: Parser<T>): Parser<T | null> {
  return (value, path) => (value === null ? null : parser(value, path));
}

function array<T>(parser: Parser<T>): Parser<T[]> {
  return (value, path) => {
    check(Array.isArray(value), path, "must be an array");
    return value.map((item, index) =>
      parser(item, `${path}[${String(index)}]`),
    );
  };
}

/**
 * Every listed field is required, and `null` is allowed only where the parser
 * says so. Fields that are not listed are dropped, so the API can add some.
 * TypeScript rejects a list that lacks a field of `T`.
 */
function object<T>(fields: { [K in keyof T]-?: Parser<T[K]> }): Parser<T> {
  return (value, path) => {
    check(
      typeof value === "object" && value !== null && !Array.isArray(value),
      path,
      "must be an object",
    );
    const input = value as Record<string, unknown>;
    const result: Partial<T> = {};
    for (const key in fields) {
      result[key] = fields[key](input[key], `${path}.${key}`);
    }
    return result as T;
  };
}

// --------------------------------------------------------------------- answers

/** The API reads at most six digits in `[Source N]`. */
const sourceId = integer(1, 999_999);
const count = integer(0);
const page = integer(1);

const answerSpan: Parser<AnswerSpan> = (value, path) => {
  const span = object<AnswerSpan>({ start: count, end: count })(value, path);
  check(span.start < span.end, path, "must not be empty");
  return span;
};

const askResponse = object<AskResponse>({
  answer: string,
  rag_status: oneOf(RAG_STATUSES),
  citation_status: oneOf(CITATION_STATUSES),
  finish_reason: nullable(oneOf(FINISH_REASONS)),
  citations: array(
    object({
      source_id: sourceId,
      chunk: object({
        chunk_id: nonBlank,
        chunk_set_id: page,
        document_id: nonBlank,
        edition_id: nonBlank,
      }),
      publication_number: nullable(string),
      publication_title: nullable(string),
      chapter: nullable(object({ number: page, title: nullable(string) })),
      pages: array(page),
      page_labels: array(
        object({ page_number: page, label: nullable(string) }),
      ),
      source_spans: array(
        object({ page_number: page, start: count, end: count }),
      ),
      verification: string,
      pdf_fingerprint_verified: boolean,
      answer_spans: array(answerSpan),
    }),
  ),
  unresolved_references: array(
    object({ source_id: sourceId, answer_spans: array(answerSpan) }),
  ),
  malformed_references: array(
    object({ reason: oneOf(MALFORMED_REASONS), answer_span: answerSpan }),
  ),
  prompt: nullable(object({ name: nonBlank, version: nonBlank })),
  provider: nullable(nonBlank),
  model: nullable(nonBlank),
  usage: nullable(
    object({ input_tokens: count, output_tokens: count, total_tokens: count }),
  ),
  timings: object({
    retrieval_ms: milliseconds,
    context_assembly_ms: milliseconds,
    prompt_ms: nullable(milliseconds),
    generation_ms: nullable(milliseconds),
    citation_ms: milliseconds,
    total_ms: milliseconds,
  }),
});

/** Which fields each status allows (`RagResult` and `classify` in the API). */
function checkStatus(response: AskResponse): void {
  const { rag_status: status, finish_reason: finish, timings } = response;
  const called =
    status !== "insufficient_evidence" && status !== "context_budget_exhausted";

  for (const [name, value] of [
    ["finish_reason", finish],
    ["prompt", response.prompt],
    ["provider", response.provider],
    ["model", response.model],
    ["timings.prompt_ms", timings.prompt_ms],
    ["timings.generation_ms", timings.generation_ms],
  ] as const) {
    check((value !== null) === called, name, `contradicts status ${status}`);
  }
  // Usage can also be unknown after a model call, but never known without one.
  check(called || response.usage === null, "usage", "needs a model call");
  if (called) {
    check(
      (finish === "stop") === (status !== "incomplete"),
      "finish_reason",
      `contradicts status ${status}`,
    );
  }
  // An incomplete answer can be anything, including empty.
  if (status === "empty_output") {
    check(response.answer === "", "answer", "must be empty");
  } else if (status !== "incomplete") {
    check(!isBlank(response.answer), "answer", "must not be blank");
  }
  const { usage } = response;
  if (usage !== null) {
    check(
      usage.total_tokens === usage.input_tokens + usage.output_tokens,
      "usage.total_tokens",
      "must be the sum",
    );
  }
}

function expectedCitationStatus(response: AskResponse): CitationStatus {
  if (response.rag_status !== "generated") return "not_applicable";
  if (
    response.unresolved_references.length > 0 ||
    response.malformed_references.length > 0
  ) {
    return "invalid_references";
  }
  return response.citations.length > 0 ? "resolved" : "missing_references";
}

/** Each citation must point at its own marker (`CitedRagResult` in the API). */
function checkCitations(response: AskResponse): void {
  const {
    citations,
    unresolved_references: unresolved,
    malformed_references: malformed,
  } = response;
  const references = [...citations, ...unresolved];
  check(
    response.rag_status === "generated" ||
      references.length + malformed.length === 0,
    "citations",
    "need a generated answer",
  );
  check(
    response.citation_status === expectedCitationStatus(response),
    "citation_status",
    "contradicts the references",
  );
  check(
    new Set(references.map((r) => r.source_id)).size === references.length,
    "source_id",
    "must be unique",
  );
  check(
    new Set(citations.map((c) => c.chunk.chunk_id)).size === citations.length,
    "chunk_id",
    "must be unique",
  );

  const characters = Array.from(response.answer);
  for (const { source_id: id, answer_spans: spans } of references) {
    check(spans.length > 0, "answer_spans", "must not be empty");
    for (const { start, end } of spans) {
      check(
        characters.slice(start, end).join("") === `[Source ${String(id)}]`,
        "answer_spans",
        "must match the marker",
      );
    }
  }
  // Both the order of each list and overlaps between lists matter to a reader
  // that replaces markers one by one.
  const firsts = (list: readonly UnresolvedReference[]) =>
    list.map((r) => r.answer_spans[0]?.start ?? 0);
  const lists = [
    firsts(citations),
    firsts(unresolved),
    malformed.map((m) => m.answer_span.start),
    ...references.map((r) => r.answer_spans.map((s) => s.start)),
  ];
  for (const starts of lists) {
    check(
      starts.every((start, i) => i === 0 || start > (starts[i - 1] ?? 0)),
      "answer_spans",
      "must be in answer order",
    );
  }
  let previousEnd = 0;
  for (const { start, end } of [
    ...references.flatMap((r) => r.answer_spans),
    ...malformed.map((m) => m.answer_span),
  ].sort((a, b) => a.start - b.start)) {
    check(start >= previousEnd, "answer_spans", "must not overlap");
    previousEnd = end;
  }
  check(previousEnd <= characters.length, "answer_spans", "must be in answer");
}

/**
 * Checks an answer against the API's contract: every field's type, then the
 * rules that connect fields. Returns a copy with the contract's fields only.
 *
 * Throws a {@link ContractError} for anything else. It never repairs a value.
 */
export function parseAskResponse(value: unknown): AskResponse {
  const response = askResponse(value, "response");
  checkStatus(response);
  checkCitations(response);
  return response;
}

// ---------------------------------------------------------------------- errors

const errorEnvelope = object<{ error: ErrorBody }>({
  error: object<ErrorBody>({
    code: oneOf(Object.keys(ERROR_STATUS) as ErrorCode[]),
    message: string,
    request_id: string,
    details: array(
      object({
        field: oneOf(["question", "body"]),
        code: oneOf(DETAIL_CODES),
      }),
    ),
  }),
});

/** Like {@link parseAskResponse}, for an error sent with HTTP `status`. */
export function parseErrorBody(value: unknown, status: number): ErrorBody {
  const { error } = errorEnvelope(value, "response");
  const expected = ERROR_STATUS[error.code];
  check(expected === null || expected === status, "error.code", "wrong status");
  return error;
}
