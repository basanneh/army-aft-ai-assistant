import { describe, expect, it } from "vitest";
import type { AskResponse, Citation } from "../api/types.ts";
import { parseAskResponse } from "../api/parse.ts";
import { CITATION, GENERATED } from "../test/askResponses.ts";
import {
  citationNotices,
  describeChapter,
  describeFingerprint,
  describePages,
  describePositions,
  describePublication,
  describeVerification,
  orNotRecorded,
  splitAnswer,
  stringIndexes,
} from "./citations.ts";

/** A valid response that cites every `[Source N]` in `answer`. */
function citing(answer: string): AskResponse {
  const spans = new Map<number, { start: number; end: number }[]>();
  for (const match of answer.matchAll(/\[Source (\d+)\]/g)) {
    const id = Number(match[1]);
    // As Python counts: code points before the marker.
    const start = Array.from(answer.slice(0, match.index)).length;
    const found = spans.get(id) ?? [];
    spans.set(id, [...found, { start, end: start + match[0].length }]);
  }
  return parseAskResponse({
    ...GENERATED,
    answer,
    citation_status: spans.size > 0 ? "resolved" : "missing_references",
    citations: [...spans].map(([id, answer_spans]) => ({
      ...CITATION,
      source_id: id,
      chunk: { ...CITATION.chunk, chunk_id: `chunk-${String(id)}` },
      answer_spans,
    })),
    unresolved_references: [],
    malformed_references: [],
  });
}

describe("stringIndexes", () => {
  it.each([
    ["", [0]],
    ["ab", [0, 1, 2]],
    ["a😀b", [0, 1, 3, 4]],
    // Two code points that look like one character.
    ["e\u0301", [0, 1, 2]],
    // Family emoji: three emoji and two joiners.
    ["👨‍👩‍👧", [0, 2, 3, 5, 6, 8]],
  ])("of %j", (text, indexes) => {
    expect(stringIndexes(text)).toEqual(indexes);
  });
});

describe("splitAnswer", () => {
  it.each([
    ["a marker at each end", "[Source 1] text [Source 2]"],
    ["adjacent markers", "Text[Source 1][Source 2]."],
    ["only a marker", "[Source 1]"],
    ["emoji before markers", "😀😀 One [Source 1]. 👨‍👩‍👧 Two [Source 2] 😀"],
    ["combining marks", "Cafe\u0301 [Source 1] n\u0303 [Source 2]"],
    ["other scripts", "中文 𠮷 [Source 1] العربية [Source 2]"],
    ["repeated markers", "a [Source 2] b [Source 1] c [Source 2]"],
    ["line breaks", "One\n[Source 1]\n\nTwo\r\n[Source 2]"],
    ["markup", "<b>[Source 1]</b> **[Source 2]**"],
  ])("keeps the text and finds each marker: %s", (_name, answer) => {
    const parts = splitAnswer(citing(answer));

    expect(parts.map(({ text }) => text).join("")).toBe(answer);
    expect(
      parts.flatMap(({ text, sourceId }) => (sourceId === null ? [] : [text])),
    ).toEqual(answer.match(/\[Source \d+\]/g));
    for (const { text, sourceId, start } of parts) {
      expect(answer.startsWith(text, start)).toBe(true);
      if (sourceId !== null) expect(text).toBe(`[Source ${String(sourceId)}]`);
    }
  });

  it("leaves unavailable and malformed markers in the text", () => {
    expect(splitAnswer(GENERATED).map((p) => [p.text, p.sourceId])).toEqual([
      ["😀 One ", null],
      ["[Source 1]", 1],
      [". Two [Source 9] ", null],
      ["[Source 1]", 1],
      [". Three [Source 0].", null],
    ]);
  });

  it("returns an answer without citations whole", () => {
    expect(splitAnswer(citing("No sources."))).toEqual([
      { text: "No sources.", sourceId: null, start: 0 },
    ]);
  });
});

describe("metadata", () => {
  const cite = (changes: Partial<Citation>): Citation => ({
    ...CITATION,
    ...changes,
  });

  it.each([
    [[{ page_number: 73, label: "5-9" }], "Printed page 5-9 (PDF page 73)"],
    [
      [{ page_number: 73, label: null }],
      "PDF page 73 (no printed page number recorded)",
    ],
    [
      [{ page_number: 73, label: "" }],
      "PDF page 73 (no printed page number recorded)",
    ],
    [
      [{ page_number: 73, label: " " }],
      "PDF page 73 (no printed page number recorded)",
    ],
    [[], "PDF page 73 (no printed page number recorded)"],
    // A label for another page is never borrowed.
    [
      [{ page_number: 74, label: "5-10" }],
      "PDF page 73 (no printed page number recorded)",
    ],
  ])("pages with labels %j", (page_labels, line) => {
    expect(describePages(cite({ pages: [73], page_labels }))).toEqual([line]);
  });

  it("lists each page of a longer passage, in order", () => {
    expect(describePages(CITATION)).toEqual([
      "Printed page 5-9 (PDF page 91)",
      "PDF page 92 (no printed page number recorded)",
    ]);
    expect(describePages(cite({ pages: [], page_labels: [] }))).toEqual([
      "Not recorded",
    ]);
  });

  it.each([
    [null, "Not recorded"],
    [{ number: 5, title: null }, "5 (title not recorded)"],
    [{ number: 5, title: "" }, "5 (title not recorded)"],
    [{ number: 5, title: "Conditioning Drills" }, "5, Conditioning Drills"],
  ])("chapter %j", (chapter, text) => {
    expect(describeChapter(cite({ chapter }))).toBe(text);
  });

  it.each([
    ["A", "B", "A, B"],
    ["A", null, "A"],
    [null, "B", "B"],
    [null, null, "Not recorded"],
    ["", " ", "Not recorded"],
  ])("publication %j, %j", (number, title, text) => {
    expect(
      describePublication(
        cite({ publication_number: number, publication_title: title }),
      ),
    ).toBe(text);
  });

  it("never claims that the text was checked against the PDF", () => {
    for (const verification of ["chunked-source", "standalone"]) {
      expect(describeVerification(cite({ verification }))).toMatch(
        /Not compared with.*PDF/,
      );
    }
    expect(describeVerification(cite({ verification: "new" }))).toBe(
      "Recorded as “new”.",
    );
    expect(describeVerification(cite({ verification: "" }))).toBe(
      "Not recorded",
    );
    expect(describeFingerprint(cite({}))).toMatch(/^Not confirmed/);
    expect(
      describeFingerprint(cite({ pdf_fingerprint_verified: true })),
    ).toMatch(/^Matched the fingerprint/);
  });

  it("describes positions and blank values", () => {
    expect(describePositions(CITATION)).toEqual(["PDF page 91: 0 to 120"]);
    expect(describePositions(cite({ source_spans: [] }))).toEqual([
      "Not recorded",
    ]);
    expect([null, "", " ", "x"].map(orNotRecorded)).toEqual([
      "Not recorded",
      "Not recorded",
      "Not recorded",
      "x",
    ]);
  });
});

describe("citationNotices", () => {
  const at = { start: 0, end: 1 };
  const missing = (...ids: number[]) => ({
    ...GENERATED,
    malformed_references: [],
    unresolved_references: ids.map((id) => ({
      source_id: id,
      answer_spans: [at],
    })),
  });

  it("is empty when every reference resolves", () => {
    expect(citationNotices(citing("x [Source 1]"))).toEqual([]);
  });

  it("says that no source is referenced, not that the reply is wrong", () => {
    expect(citationNotices(citing("x"))).toEqual([
      "This reply does not reference any source.",
    ]);
  });

  it("names each unavailable source once", () => {
    expect(citationNotices(missing(9))).toEqual([
      "Source 9 was not among the passages given to the AI model, so there is nothing to show for it.",
    ]);
    expect(citationNotices(missing(9, 12, 7))[0]).toMatch(
      /^Source 9, Source 12, and Source 7 were not among/,
    );
  });

  it.each([
    [1, "One source reference in this reply could not be read."],
    [3, "3 source references in this reply could not be read."],
  ])("counts %i malformed", (count, notice) => {
    expect(
      citationNotices({
        ...GENERATED,
        unresolved_references: [],
        malformed_references: Array.from({ length: count }, () => ({
          reason: "zero",
          answer_span: at,
        })),
      }),
    ).toEqual([notice]);
  });
});
