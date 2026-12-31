import type { AskResponse, Citation } from "../api/types.ts";

// Shaped like the API's responses. The answers are placeholders, not guidance.

const ANSWER =
  "😀 One [Source 1]. Two [Source 9] [Source 1]. Three [Source 0].";

export const CITATION: Citation = {
  source_id: 1,
  chunk: {
    chunk_id: "chunk-a",
    chunk_set_id: 47,
    document_id: "document-a",
    edition_id: "edition-a",
  },
  publication_number: "ATP 7-22.02",
  publication_title: "Holistic Health and Fitness Drills and Exercises",
  chapter: { number: 5, title: null },
  pages: [91, 92],
  page_labels: [
    { page_number: 91, label: "5-9" },
    { page_number: 92, label: null },
  ],
  source_spans: [{ page_number: 91, start: 0, end: 120 }],
  verification: "chunked-source",
  pdf_fingerprint_verified: false,
  answer_spans: [
    { start: 6, end: 16 },
    { start: 33, end: 43 },
  ],
};

/** A generated answer with every kind of reference and all metadata. */
export const GENERATED: AskResponse = {
  answer: ANSWER,
  rag_status: "generated",
  citation_status: "invalid_references",
  finish_reason: "stop",
  citations: [CITATION],
  unresolved_references: [
    { source_id: 9, answer_spans: [{ start: 22, end: 32 }] },
  ],
  malformed_references: [
    { reason: "zero", answer_span: { start: 51, end: 61 } },
  ],
  prompt: { name: "grounded_answer", version: "1.2.0" },
  provider: "anthropic",
  model: "model-a",
  usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 },
  timings: {
    retrieval_ms: 12.5,
    context_assembly_ms: 0.4,
    prompt_ms: 0.1,
    generation_ms: 900,
    citation_ms: 0.2,
    total_ms: 913.2,
  },
};

const NO_REFERENCES = {
  citation_status: "not_applicable",
  citations: [],
  unresolved_references: [],
  malformed_references: [],
} as const;

export const INCOMPLETE: AskResponse = {
  ...GENERATED,
  ...NO_REFERENCES,
  answer: "Partial",
  rag_status: "incomplete",
  finish_reason: "length",
};

export const EMPTY_OUTPUT: AskResponse = {
  ...GENERATED,
  ...NO_REFERENCES,
  answer: "",
  rag_status: "empty_output",
};

export const INSUFFICIENT_EVIDENCE: AskResponse = {
  ...NO_REFERENCES,
  answer: "The supplied evidence does not answer this question.",
  rag_status: "insufficient_evidence",
  finish_reason: null,
  prompt: null,
  provider: null,
  model: null,
  usage: null,
  timings: { ...GENERATED.timings, prompt_ms: null, generation_ms: null },
};

export const CONTEXT_BUDGET_EXHAUSTED: AskResponse = {
  ...INSUFFICIENT_EVIDENCE,
  answer:
    "Retrieved evidence could not fit within the configured context budget.",
  rag_status: "context_budget_exhausted",
};
