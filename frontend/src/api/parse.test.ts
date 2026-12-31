import { describe, expect, it } from "vitest";
import {
  CITATION,
  CONTEXT_BUDGET_EXHAUSTED,
  EMPTY_OUTPUT,
  GENERATED,
  INCOMPLETE,
  INSUFFICIENT_EVIDENCE,
} from "../test/askResponses.ts";
import { ContractError, parseAskResponse, parseErrorBody } from "./parse.ts";
import type { AskResponse } from "./types.ts";

type Path = (string | number)[];

/** Every place in `value` that holds something, containers included. */
function paths(value: unknown, prefix: Path = []): Path[] {
  if (typeof value !== "object" || value === null) return [prefix];
  return [
    prefix,
    ...Object.entries(value).flatMap(([key, item]) =>
      paths(item, [...prefix, Array.isArray(value) ? Number(key) : key]),
    ),
  ];
}

/** A copy of `source` with one place replaced, or deleted if `undefined`. */
function change(source: unknown, path: Path, replacement: unknown): unknown {
  const copy: unknown = structuredClone(source);
  let parent = copy as Record<string | number, unknown>;
  for (const key of path.slice(0, -1)) {
    parent = parent[key] as Record<string | number, unknown>;
  }
  const last = path.at(-1);
  if (last === undefined) return replacement;
  if (replacement === undefined) Reflect.deleteProperty(parent, last);
  else parent[last] = replacement;
  return copy;
}

const all = paths(GENERATED);
const named = all.filter((path) => typeof path.at(-1) === "string");
const NULLABLE =
  /(^|\.)(publication_number|publication_title|title|label|chapter|usage)$/;

describe("a valid answer", () => {
  it.each([
    ["generated", GENERATED],
    ["incomplete", INCOMPLETE],
    ["incomplete without text", { ...INCOMPLETE, answer: "" }],
    [
      "incomplete for another reason",
      { ...INCOMPLETE, finish_reason: "other" },
    ],
    ["empty_output", EMPTY_OUTPUT],
    ["insufficient_evidence", INSUFFICIENT_EVIDENCE],
    ["context_budget_exhausted", CONTEXT_BUDGET_EXHAUSTED],
    ["unknown usage", { ...GENERATED, usage: null }],
  ])("keeps every field: %s", (_name, response) => {
    const received: unknown = JSON.parse(JSON.stringify(response));
    expect(parseAskResponse(received)).toEqual(response);
  });

  it("keeps missing metadata null instead of inventing it", () => {
    const bare = {
      ...CITATION,
      publication_number: null,
      publication_title: null,
      chapter: null,
      page_labels: [],
    };
    const response = { ...GENERATED, citations: [bare] };
    expect(parseAskResponse(response).citations[0]).toEqual(bare);
  });

  it("drops fields that are not in the contract", () => {
    const parsed = parseAskResponse({ ...GENERATED, added_later: "x" });
    expect(parsed).toEqual(GENERATED);
  });
});

describe("a wrong shape", () => {
  it.each(named.map((path) => [path.join("."), path] as const))(
    "is rejected without %s",
    (_name, path) => {
      expect(() =>
        parseAskResponse(change(GENERATED, path, undefined)),
      ).toThrow(ContractError);
    },
  );

  // Symbols and functions cannot come from JSON; an object in place of a
  // primitive, or a string in place of a container, is wrong for every field.
  it.each(all.map((path) => [path.join(".") || "(root)", path] as const))(
    "is rejected with a wrong type at %s",
    (_name, path) => {
      let current: unknown = GENERATED;
      for (const key of path) {
        current = (current as Record<string | number, unknown>)[key];
      }
      const wrong =
        typeof current === "object" && current !== null ? "text" : {};
      expect(() => parseAskResponse(change(GENERATED, path, wrong))).toThrow(
        ContractError,
      );
    },
  );

  it.each(
    named
      .filter((path) => !NULLABLE.test(path.join(".")))
      .map((path) => [path.join("."), path] as const),
  )("is rejected with null at %s", (_name, path) => {
    expect(() => parseAskResponse(change(GENERATED, path, null))).toThrow(
      ContractError,
    );
  });

  it.each([
    ["an unknown RAG status", ["rag_status"], "done"],
    ["an unknown citation status", ["citation_status"], "ok"],
    ["an unknown finish reason", ["finish_reason"], "refusal"],
    ["an unknown reason", ["malformed_references", 0, "reason"], "odd"],
    ["a fractional page", ["citations", 0, "pages", 0], 1.5],
    ["page 0", ["citations", 0, "pages", 0], 0],
    ["a number as text", ["usage", "input_tokens"], "10"],
    ["a negative time", ["timings", "total_ms"], -1],
    ["an infinite time", ["timings", "total_ms"], Infinity],
    ["source 0", ["unresolved_references", 0, "source_id"], 0],
  ] as [string, Path, unknown][])(
    "is rejected with %s",
    (_name, path, value) => {
      expect(() => parseAskResponse(change(GENERATED, path, value))).toThrow(
        ContractError,
      );
    },
  );

  it.each([undefined, null, [], "text", 1])("is rejected: %j", (value) => {
    expect(() => parseAskResponse(value)).toThrow(ContractError);
  });

  it("is reported by place, without the value", () => {
    const bad = change(
      GENERATED,
      ["citations", 0, "chunk", "chunk_id"],
      ["SECRET"],
    );
    expect(() => parseAskResponse(bad)).toThrow(
      /^response\.citations\[0\]\.chunk\.chunk_id: must be a string$/,
    );
  });
});

describe("a contradiction", () => {
  const span = (start: number, end: number) => ({ start, end });
  const cases: [string, Partial<AskResponse>, AskResponse?][] = [
    [
      "a blank generated answer",
      {
        answer: " \n",
        citations: [],
        unresolved_references: [],
        malformed_references: [],
        citation_status: "missing_references",
      },
    ],
    ["a generated answer that stopped early", { finish_reason: "length" }],
    [
      "an incomplete answer that stopped normally",
      { finish_reason: "stop" },
      INCOMPLETE,
    ],
    ["empty output with text", { answer: "text" }, EMPTY_OUTPUT],
    ["an answer without a model", { model: null }],
    ["an answer without a provider", { provider: null }],
    ["an answer without a prompt", { prompt: null }],
    ["an answer without a finish reason", { finish_reason: null }],
    [
      "an answer without a generation time",
      { timings: { ...GENERATED.timings, generation_ms: null } },
    ],
    ["no evidence, but a model", { model: "model-a" }, INSUFFICIENT_EVIDENCE],
    [
      "no evidence, but usage",
      { usage: GENERATED.usage },
      INSUFFICIENT_EVIDENCE,
    ],
    [
      "no context, but a prompt",
      { prompt: GENERATED.prompt },
      CONTEXT_BUDGET_EXHAUSTED,
    ],
    [
      "no context, but a generation time",
      { timings: GENERATED.timings },
      CONTEXT_BUDGET_EXHAUSTED,
    ],
    ["no evidence and no text", { answer: "" }, INSUFFICIENT_EVIDENCE],
    [
      "a wrong token total",
      { usage: { input_tokens: 1, output_tokens: 1, total_tokens: 3 } },
    ],
    ["resolved with unresolved references", { citation_status: "resolved" }],
    [
      "missing references with citations",
      {
        citation_status: "missing_references",
        unresolved_references: [],
        malformed_references: [],
      },
    ],
    [
      "resolved without citations",
      {
        citation_status: "resolved",
        citations: [],
        unresolved_references: [],
        malformed_references: [],
      },
    ],
    [
      "citations on an incomplete answer",
      { citations: [CITATION] },
      INCOMPLETE,
    ],
    [
      "a resolved status on an incomplete answer",
      { citation_status: "resolved" },
      INCOMPLETE,
    ],
    [
      "a source both resolved and unresolved",
      {
        unresolved_references: [{ source_id: 1, answer_spans: [span(33, 43)] }],
        citations: [{ ...CITATION, answer_spans: [span(6, 16)] }],
      },
    ],
    [
      "a citation without a place in the answer",
      { citations: [{ ...CITATION, answer_spans: [] }] },
    ],
    [
      "a span that misses its marker",
      { citations: [{ ...CITATION, answer_spans: [span(5, 15)] }] },
    ],
    // The right offsets if an emoji counted as two characters.
    [
      "a span in UTF-16 units",
      { citations: [{ ...CITATION, answer_spans: [span(7, 17)] }] },
    ],
    [
      "a marker for another source",
      { citations: [{ ...CITATION, source_id: 2 }] },
    ],
    [
      "spans out of order",
      {
        citations: [{ ...CITATION, answer_spans: [span(33, 43), span(6, 16)] }],
      },
    ],
    [
      "a repeated span",
      {
        citations: [{ ...CITATION, answer_spans: [span(6, 16), span(6, 16)] }],
      },
    ],
    [
      "an empty span",
      { malformed_references: [{ reason: "zero", answer_span: span(51, 51) }] },
    ],
    [
      "a span beyond the answer",
      {
        malformed_references: [{ reason: "zero", answer_span: span(51, 500) }],
      },
    ],
    [
      "overlapping markers",
      { malformed_references: [{ reason: "zero", answer_span: span(10, 20) }] },
    ],
  ];

  it.each(cases)("is rejected: %s", (_name, changes, base = GENERATED) => {
    expect(() => parseAskResponse(base)).not.toThrow();
    expect(() => parseAskResponse({ ...base, ...changes })).toThrow(
      ContractError,
    );
  });

  it("is rejected: one chunk under two sources", () => {
    const answer = "[Source 1] [Source 2]";
    const first = { ...CITATION, answer_spans: [span(0, 10)] };
    const second = { ...first, source_id: 2, answer_spans: [span(11, 21)] };
    const base = {
      ...GENERATED,
      answer,
      citation_status: "resolved",
      unresolved_references: [],
      malformed_references: [],
    };
    const other = { ...second, chunk: { ...CITATION.chunk, chunk_id: "b" } };
    expect(() =>
      parseAskResponse({ ...base, citations: [first, other] }),
    ).not.toThrow();
    expect(() =>
      parseAskResponse({ ...base, citations: [first, second] }),
    ).toThrow(/chunk_id/);
    expect(() =>
      parseAskResponse({ ...base, citations: [other, first] }),
    ).toThrow(/order/);
  });
});

describe("an error", () => {
  const error = {
    code: "invalid_request",
    message: "The request is invalid.",
    request_id: "0".repeat(32),
    details: [{ field: "question", code: "too_long" }],
  };

  it("is returned if it matches the contract", () => {
    expect(parseErrorBody({ error }, 422)).toEqual(error);
  });

  it.each([
    ["another status", { error }, 500],
    ["an unknown code", { error: { ...error, code: "x" } }, 422],
    [
      "an inherited name as code",
      { error: { ...error, code: "toString" } },
      422,
    ],
    ["no request ID", { error: { ...error, request_id: undefined } }, 422],
    [
      "an unknown detail",
      { error: { ...error, details: [{ field: "question", code: "x" }] } },
      422,
    ],
    ["FastAPI's default shape", { detail: "Not Found" }, 422],
    ["no body", undefined, 502],
  ])("is rejected with %s", (_name, body, status) => {
    expect(() => parseErrorBody(body, status)).toThrow(ContractError);
  });
});
