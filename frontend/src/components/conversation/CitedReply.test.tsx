import { fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { parseAskResponse } from "../../api/parse.ts";
import {
  type AskResponse,
  type Citation,
  MALFORMED_REASONS,
} from "../../api/types.ts";
import App from "../../App.tsx";
import {
  CITATION,
  CONTEXT_BUDGET_EXHAUSTED,
  EMPTY_OUTPUT,
  GENERATED,
  INCOMPLETE,
  INSUFFICIENT_EVIDENCE,
} from "../../test/askResponses.ts";
import { createDeferredService } from "../../test/deferredService.ts";

const span = (start: number) => ({ start, end: start + 10 });

/** Refers to source 2, then 1, then 2 twice more. */
const REPEATED = parseAskResponse({
  ...GENERATED,
  answer: "[Source 2][Source 1][Source 2][Source 2]",
  citation_status: "resolved",
  citations: [
    {
      ...CITATION,
      source_id: 2,
      chunk: { ...CITATION.chunk, chunk_id: "chunk-b" },
      answer_spans: [span(0), span(20), span(30)],
    },
    { ...CITATION, answer_spans: [span(10)] },
  ],
  unresolved_references: [],
  malformed_references: [],
});

function withCitation(changes: Partial<Citation>): AskResponse {
  return parseAskResponse({
    ...GENERATED,
    citations: [{ ...CITATION, ...changes }],
  });
}

async function show(...responses: AskResponse[]) {
  const { service, call } = createDeferredService(false);
  render(<App answerService={service} />);
  const input = screen.getByRole("textbox", { name: "Your question" });
  for (const [index, response] of responses.entries()) {
    fireEvent.change(input, { target: { value: "Question" } });
    fireEvent.keyDown(input, { key: "Enter", keyCode: 13 });
    await call(index).answer(response.answer, response);
  }
}

/** The nth reply, as queries. */
const reply = (index = 0) => {
  const messages = screen
    .getByRole("region", { name: "Conversation" })
    .querySelectorAll<HTMLElement>("ol > li");
  const found = messages[index * 2 + 1];
  if (found === undefined) throw new Error("No such reply");
  return within(found);
};
const references = (id: number, index = 0) =>
  reply(index).getAllByRole("button", { name: `[Source ${String(id)}]` });
const card = (id: number, index = 0) =>
  reply(index).getByRole("group", { name: `Source ${String(id)}` });
const goBack = (id: number, index = 0) =>
  fireEvent.click(
    within(card(id, index)).getByRole("button", { name: "Back to answer" }),
  );
const nth = (elements: HTMLElement[], index: number) => {
  const element = elements[index];
  if (element === undefined) throw new Error("No such element");
  return element;
};

beforeEach(() => {
  window.history.replaceState(null, "", "/");
});

describe("references", () => {
  it("open their source and return to exactly the one used", async () => {
    await show(REPEATED);
    const buttons = references(2);
    expect(buttons).toHaveLength(3);

    for (const index of [2, 0, 1]) {
      fireEvent.click(nth(buttons, index));
      expect(card(2)).toHaveFocus();
      goBack(2);
      expect(nth(buttons, index)).toHaveFocus();
    }
  });

  // jsdom has no styles. That the outline is drawn was checked in browsers.
  it("show their outline on any focus, as sources do", async () => {
    await show(REPEATED);
    const outline = /(^| )focus:outline-2 .*focus:outline-brand-600/;
    for (const button of references(2)) {
      expect(button.className).toMatch(outline);
    }
    expect(card(2).className).toMatch(outline);
  });

  it("remember the place for each source separately", async () => {
    await show(REPEATED);
    fireEvent.click(nth(references(2), 1));
    fireEvent.click(nth(references(1), 0));
    expect(card(1)).toHaveFocus();

    goBack(2);
    expect(nth(references(2), 1)).toHaveFocus();
    goBack(1);
    expect(nth(references(1), 0)).toHaveFocus();
  });

  it("return to the first one if none was used", async () => {
    await show(REPEATED);
    goBack(2);
    expect(nth(references(2), 0)).toHaveFocus();
  });

  it("stay within their own reply", async () => {
    await show(REPEATED, GENERATED, REPEATED);
    fireEvent.click(nth(references(2, 2), 2));
    expect(card(2, 2)).toHaveFocus();
    fireEvent.click(nth(references(1, 1), 1));
    expect(card(1, 1)).toHaveFocus();
    expect(card(1, 0)).not.toHaveFocus();

    // The first reply's source was never opened, so it returns to its start.
    goBack(2, 0);
    expect(nth(references(2, 0), 0)).toHaveFocus();
    goBack(1, 1);
    expect(nth(references(1, 1), 1)).toHaveFocus();
    goBack(2, 2);
    expect(nth(references(2, 2), 2)).toHaveFocus();
  });

  it("use no element id twice", async () => {
    await show(REPEATED, REPEATED);
    const ids = Array.from(document.querySelectorAll("[id]"), (e) => e.id);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it("change neither the URL nor the view, and ask nothing", async () => {
    await show(REPEATED);
    fireEvent.click(nth(references(1), 0));
    expect(window.location.hash).toBe("");
    expect(
      screen.getByRole("heading", { level: 1, name: "Assistant" }),
    ).toBeInTheDocument();
  });

  it("return to the one used last after a visit to About, too", async () => {
    await show(REPEATED, REPEATED);
    fireEvent.click(nth(references(2), 2));
    fireEvent.click(nth(references(2, 1), 1));
    for (const hash of ["#/about", "#/"]) {
      window.history.replaceState(null, "", hash);
      fireEvent(window, new HashChangeEvent("hashchange"));
    }
    goBack(2);
    expect(nth(references(2), 2)).toHaveFocus();
    goBack(2, 1);
    expect(nth(references(2, 1), 1)).toHaveFocus();
    // Never opened, so its first reference.
    goBack(1);
    expect(nth(references(1), 0)).toHaveFocus();
  });
});

it.each([
  ["fits", 300, "nearest"],
  ["is taller than the window", 500, "start"],
])("scrolls to a source that %s", async (_name, height, block) => {
  await show(GENERATED);
  const region = screen.getByRole("region", { name: "Conversation" });
  Object.defineProperty(region, "clientHeight", { value: 400 });
  Object.defineProperty(card(1), "offsetHeight", { value: height });
  const scroll = vi.spyOn(card(1), "scrollIntoView");

  fireEvent.click(nth(references(1), 0));

  expect(card(1)).toHaveFocus();
  expect(scroll).toHaveBeenCalledExactlyOnceWith({ block });
});

describe("sources", () => {
  it("are listed once each, in the API's order, with its numbers", async () => {
    await show(REPEATED);
    const list = reply().getByRole("list", { name: "Sources for this reply" });
    const cards = within(list).getAllByRole("listitem");
    expect(cards).toHaveLength(2);
    expect(cards[0]).toHaveTextContent(/^Source 2Referenced 3 times/);
    expect(cards[1]).toHaveTextContent(/^Source 1Referenced once/);
  });

  it("show publication, chapter and both kinds of page number", async () => {
    await show(GENERATED);
    expect(card(1)).toHaveTextContent(
      "ATP 7-22.02, Holistic Health and Fitness Drills and Exercises",
    );
    expect(card(1)).toHaveTextContent("5 (title not recorded)");
    expect(card(1)).toHaveTextContent("Printed page 5-9 (PDF page 91)");
    expect(card(1)).toHaveTextContent(
      "PDF page 92 (no printed page number recorded)",
    );
  });

  it("keep the technical details closed until opened", async () => {
    await show(GENERATED);
    const details = card(1).querySelector("details");
    expect(details).not.toHaveAttribute("open");
    expect(details).toHaveTextContent(/Not compared with the PDF/);
    expect(details).toHaveTextContent(/Not confirmed against a fingerprint/);
    expect(details).toHaveTextContent(/chunk-a/);
    const summary = details?.querySelector("summary");
    expect(summary).toHaveTextContent(/^Technical details$/);
    expect(summary).toHaveAccessibleDescription("Source 1");
  });

  it("say what is missing instead of filling it in", async () => {
    await show(
      withCitation({
        publication_number: null,
        publication_title: null,
        chapter: null,
        pages: [3],
        page_labels: [{ page_number: 3, label: "" }],
        source_spans: [],
      }),
    );
    expect(card(1)).toHaveTextContent(/PublicationNot recorded/);
    expect(card(1)).toHaveTextContent(/ChapterNot recorded/);
    expect(card(1)).toHaveTextContent(
      "PDF page 3 (no printed page number recorded)",
    );
    expect(card(1)).not.toHaveTextContent(/null|undefined|ATP 7-22\.02/);
  });

  it("show markup in metadata and answers as text", async () => {
    const html = '<img src=x onerror="alert(1)"> [a](javascript:alert(1))';
    const answer = `${html} [Source 1]`;
    const start = answer.length - 10;
    await show(
      parseAskResponse({
        ...GENERATED,
        answer,
        citation_status: "resolved",
        citations: [
          {
            ...CITATION,
            publication_title: html,
            chapter: { number: 1, title: html },
            page_labels: [{ page_number: 91, label: html }],
            verification: html,
            chunk: { ...CITATION.chunk, chunk_id: html },
            answer_spans: [span(start)],
          },
        ],
        unresolved_references: [],
        malformed_references: [],
      }),
    );
    const main = screen.getByRole("main");
    expect(main.textContent.split(html)).toHaveLength(7);
    expect(main.querySelector("img, a[href^=javascript]")).toBeNull();
  });
});

describe("citation status", () => {
  const caveat =
    /does not show that a passage supports the statement, or that the statement is correct/;

  it("resolved: sources with their limits, and no claim of proof", async () => {
    await show(REPEATED);
    expect(document.body).toHaveTextContent(caveat);
    expect(document.body).not.toHaveTextContent(
      /could not be read|not among|\bverified\b|\bproven\b|\baccurate\b/i,
    );
  });

  it("invalid_references: valid sources stay, the rest is explained", async () => {
    await show(GENERATED);
    expect(references(1)).toHaveLength(2);
    expect(reply().queryByRole("button", { name: /Source [09]\]/ })).toBeNull();
    expect(document.body).toHaveTextContent(/Source 9 was not among/);
    expect(document.body).toHaveTextContent(
      /One source reference .* not be read/,
    );
    expect(document.body).toHaveTextContent(caveat);
    // The answer's own text is unchanged.
    expect(references(1)[0]?.parentElement?.textContent).toBe(GENERATED.answer);
  });

  it("invalid_references without any source: no empty list", async () => {
    await show(
      parseAskResponse({
        ...GENERATED,
        answer: "[Source 9]",
        citations: [],
        unresolved_references: [{ source_id: 9, answer_spans: [span(0)] }],
        malformed_references: [],
      }),
    );
    expect(document.body).toHaveTextContent(/Source 9 was not among/);
    expect(document.body).not.toHaveTextContent("Sources for this reply");
  });

  it.each(MALFORMED_REASONS)(
    "a malformed marker, %s: no jargon",
    async (reason) => {
      await show(
        parseAskResponse({
          ...GENERATED,
          answer: "Text [source x]",
          citations: [],
          unresolved_references: [],
          malformed_references: [{ reason, answer_span: span(5) }],
        }),
      );
      expect(reply().getByText("Text [source x]")).toBeInTheDocument();
      expect(document.body).toHaveTextContent("could not be read");
      expect(document.body).not.toHaveTextContent(reason);
    },
  );

  it("missing_references: said plainly, without calling it wrong", async () => {
    await show(
      parseAskResponse({
        ...GENERATED,
        answer: "The passages do not answer this.",
        citation_status: "missing_references",
        citations: [],
        unresolved_references: [],
        malformed_references: [],
      }),
    );
    expect(document.body).toHaveTextContent(
      "This reply does not reference any source.",
    );
    expect(document.body).not.toHaveTextContent("Sources for this reply");
  });

  it("not_applicable: markers in a partial reply are unchecked text", async () => {
    await show({ ...INCOMPLETE, answer: "Partial [Source 1] and [Source" });
    expect(reply().getByText("Partial [Source 1] and [Source")).toBeVisible();
    expect(reply().queryAllByRole("button")).toHaveLength(0);
    expect(document.body).toHaveTextContent(
      /any source references in it were not checked/,
    );
    expect(document.body).not.toHaveTextContent(
      /Sources for this reply|does not reference any source/,
    );
  });

  it.each([
    ["empty_output", EMPTY_OUTPUT],
    ["insufficient_evidence", INSUFFICIENT_EVIDENCE],
    ["context_budget_exhausted", CONTEXT_BUDGET_EXHAUSTED],
  ])("not_applicable, %s: nothing about sources", async (_name, response) => {
    await show(response);
    expect(document.body).not.toHaveTextContent(
      /Sources for this reply|does not reference any source|not checked/,
    );
  });
});
