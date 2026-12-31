import { useRef } from "react";
import type { AskResponse } from "../../api/types.ts";
import { citationNotices, splitAnswer } from "../../chat/citations.ts";
import { CONTENT_ID } from "../../navigation.ts";
import { AnswerText } from "./AnswerText.tsx";
import { SourceList } from "./SourceList.tsx";

/** Remembers an element until React removes it. */
function register<T>(elements: Map<number, T>, id: number, element: T) {
  elements.set(id, element);
  return () => {
    if (elements.get(id) === element) elements.delete(id);
  };
}

/** Focuses a source. One too tall for the window shows from its start. */
function showCard(card: HTMLElement) {
  // The browser's own scrolling would centre it, which can hide its heading.
  card.focus({ preventScroll: true });
  const region = document.getElementById(CONTENT_ID);
  // On short windows the page scrolls, and the region is taller than it.
  const room = Math.min(region?.clientHeight ?? Infinity, window.innerHeight);
  card.scrollIntoView({
    block: card.offsetHeight > room ? "start" : "nearest",
  });
}

/**
 * A generated answer with its sources.
 *
 * Source numbers mean something only within one response. Each reply keeps its
 * own elements here, so a reference cannot reach another reply's sources.
 */
export function CitedReply({ response }: { response: AskResponse }) {
  const cards = useRef(new Map<number, HTMLElement>());
  const firstReferences = useRef(new Map<number, HTMLElement>());
  /** The reference last used for each source: one source can have several. */
  const usedReferences = useRef(new Map<number, HTMLElement>());

  const notices = citationNotices(response);
  return (
    <>
      <AnswerText
        parts={splitAnswer(response)}
        firstReferenceRef={(sourceId, button) =>
          register(firstReferences.current, sourceId, button)
        }
        onOpenSource={(sourceId, button) => {
          usedReferences.current.set(sourceId, button);
          const card = cards.current.get(sourceId);
          if (card !== undefined) showCard(card);
        }}
      />
      {notices.map((notice) => (
        <p key={notice} className="mt-2 text-sm text-neutral-600">
          {notice}
        </p>
      ))}
      {response.citations.length > 0 && (
        <SourceList
          citations={response.citations}
          cardRef={(sourceId, card) => register(cards.current, sourceId, card)}
          onBack={(sourceId) => {
            const reference =
              usedReferences.current.get(sourceId) ??
              firstReferences.current.get(sourceId);
            reference?.focus();
          }}
        />
      )}
    </>
  );
}
