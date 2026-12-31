import { useRef } from "react";
import type { AskResponse } from "../../api/types.ts";
import { citationNotices, splitAnswer } from "../../chat/citations.ts";
import type { AssistantMessage } from "../../chat/messages.ts";
import { CONTENT_ID } from "../../navigation.ts";
import { AnswerText } from "./AnswerText.tsx";
import { SourceList } from "./SourceList.tsx";

/**
 * For each source of a message, where the reference used last starts. Kept here
 * because the view, with its elements, is removed while About is shown. Weak:
 * it is forgotten together with the message. Keyed by message, not by response,
 * so that replies stay separate.
 */
const lastUsed = new WeakMap<AssistantMessage, Map<number, number>>();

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
export function CitedReply({
  message,
  response,
}: {
  message: AssistantMessage;
  response: AskResponse;
}) {
  const cards = useRef(new Map<number, HTMLElement>());
  /** By where they start: one source can have several. */
  const references = useRef(new Map<number, HTMLElement>());

  const parts = splitAnswer(response);
  const notices = citationNotices(response);
  return (
    <>
      <AnswerText
        parts={parts}
        referenceRef={(start, button) =>
          register(references.current, start, button)
        }
        onOpenSource={(sourceId, start) => {
          const used = lastUsed.get(message) ?? new Map<number, number>();
          lastUsed.set(message, used.set(sourceId, start));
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
            const start =
              lastUsed.get(message)?.get(sourceId) ??
              parts.find((part) => part.sourceId === sourceId)?.start;
            if (start !== undefined) references.current.get(start)?.focus();
          }}
        />
      )}
    </>
  );
}
