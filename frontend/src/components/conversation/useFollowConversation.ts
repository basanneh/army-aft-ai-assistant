import { type RefObject, useLayoutEffect, useRef } from "react";
import type { AssistantMessage } from "../../chat/messages.ts";
import { CONTENT_ID } from "../../navigation.ts";

/** Closer to the end than this counts as being at the end. One press of the up
 * arrow key scrolls further. */
const END_TOLERANCE = 32;

/** What scrolls: the view's `ScrollRegion`, or the page on short windows. */
function getScroller(): HTMLElement {
  const region = document.getElementById(CONTENT_ID);
  return region !== null && getComputedStyle(region).overflowY === "auto"
    ? region
    : document.documentElement;
}

/** The part of the window in which messages can be seen. */
function visibleBounds(): { top: number; bottom: number } {
  const region = document.getElementById(CONTENT_ID)?.getBoundingClientRect();
  return {
    top: Math.max(region?.top ?? 0, 0),
    bottom: Math.min(region?.bottom ?? Infinity, window.innerHeight),
  };
}

interface Position {
  /** The user has not scrolled away, so the next reply should be shown. */
  following: boolean;
  /** Stay at the end when sizes change. False while a message is shown from its
   * start, even if that happens to be close to the end. */
  holdEnd: boolean;
  /** The end was in view when last measured, for whatever reason. */
  atEnd: boolean;
  scrollTop: number;
  clientHeight: number;
  scrollHeight: number;
}

/** Records where we are, without deciding what to follow or hold. */
function measure(position: Position): void {
  const { scrollTop, scrollHeight, clientHeight } = getScroller();
  position.scrollTop = scrollTop;
  position.clientHeight = clientHeight;
  position.scrollHeight = scrollHeight;
  position.atEnd = scrollHeight - clientHeight - scrollTop <= END_TOLERANCE;
}

function scrollToEnd(): void {
  const scroller = getScroller();
  scroller.scrollTop = scroller.scrollHeight;
}

/**
 * Keeps the newest message in view, unless the user scrolls away from it.
 *
 * - Asking, retrying or coming back to the view always shows the active message.
 *   A new question that does not fit with its placeholder shows from its start.
 * - A reply is shown if the user has not scrolled away since. One too tall for
 *   the window is shown from its beginning.
 * - When the conversation area changes size, for example because the question box
 *   grows, a user at the end stays at the end.
 * - Opening or closing a message's details does not move the user.
 *
 * The user's intent comes from scrolling and from opening details only. When a
 * size change makes the browser move the scroll position, its scroll event can
 * arrive before or after the resize observer runs. Neither order counts as intent.
 */
export function useFollowConversation(
  itemRef: RefObject<HTMLElement | null>,
  active: AssistantMessage | null,
  activeIsLast: boolean,
): void {
  const positionRef = useRef<Position>({
    following: true,
    holdEnd: true,
    atEnd: true,
    scrollTop: 0,
    clientHeight: 0,
    scrollHeight: 0,
  });
  const mounted = useRef(false);

  useLayoutEffect(() => {
    const position = positionRef.current;
    const onScroll = () => {
      const { scrollTop, scrollHeight, clientHeight } = getScroller();
      // Event first: a size changed, so the observer is about to handle it.
      const resizing =
        position.clientHeight !== clientHeight ||
        position.scrollHeight !== scrollHeight;
      // Observer first, or our own scrolling: this position is already known.
      const known = position.scrollTop === scrollTop;
      if (resizing || known) return;
      measure(position);
      position.following = position.holdEnd = position.atEnd;
    };
    // Opening or closing details is the user reading there: stay, and decide
    // by the new position, as after scrolling. Not every way sends a click: the
    // browser's find-in-page opens details that contain a match.
    let toggled = false;
    const onToggle = (changes: MutationRecord[]) => {
      if (changes.length === 0) return;
      toggled = true;
      position.holdEnd = false;
    };
    const detailsObserver = new MutationObserver(onToggle);
    const observer = new ResizeObserver(() => {
      // Chrome's find-in-page opens details while rendering, and then this runs
      // before the mutation observer. Its changes are already waiting.
      onToggle(detailsObserver.takeRecords());
      if (position.holdEnd) scrollToEnd();
      measure(position);
      if (toggled) position.following = position.holdEnd = position.atEnd;
      toggled = false;
    });

    // Captured, because an element's scroll events do not bubble.
    document.addEventListener("scroll", onScroll, { capture: true });
    const region = document.getElementById(CONTENT_ID);
    if (region !== null) observer.observe(region);
    // On short windows the page grows instead of the region shrinking.
    observer.observe(document.body);
    const list = itemRef.current?.parentElement;
    if (list) {
      observer.observe(list);
      // Only `details` in messages: nothing else in there has this attribute.
      detailsObserver.observe(list, {
        subtree: true,
        attributeFilter: ["open"],
      });
    }
    return () => {
      document.removeEventListener("scroll", onScroll, { capture: true });
      detailsObserver.disconnect();
      observer.disconnect();
    };
  }, [itemRef]);

  const id = active?.id;
  const status = active?.status;
  useLayoutEffect(() => {
    const item = itemRef.current;
    if (item === null) return;
    const position = positionRef.current;
    const force = status === "pending" || !mounted.current;
    mounted.current = true;

    const { top, bottom } = visibleBounds();
    if (activeIsLast) {
      // atEnd covers a user whom a size change, not scrolling, put at the end.
      if (!force && !position.following && !position.atEnd) {
        // The reply changed the content's height. Record that, or the user's
        // next scroll would look like part of a size change.
        measure(position);
        return;
      }
      scrollToEnd();
      // While waiting, the question matters more than its placeholder.
      const first =
        status === "pending" ? (item.previousElementSibling ?? item) : item;
      const cutOff = first.getBoundingClientRect().top < top;
      if (cutOff) first.scrollIntoView({ block: "start" });
      measure(position);
      position.following = true;
      position.holdEnd = !cutOff;
    } else {
      // A retried earlier message: show it without leaving that place.
      const rect = item.getBoundingClientRect();
      if (!force && (rect.top < top || rect.top >= bottom)) {
        measure(position);
        return;
      }
      const fits = rect.height <= bottom - top;
      item.scrollIntoView({ block: fits ? "nearest" : "start" });
      measure(position);
      position.following = position.holdEnd = position.atEnd;
    }
  }, [itemRef, id, status, activeIsLast]);
}
