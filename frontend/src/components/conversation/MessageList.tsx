import { useLayoutEffect, useRef } from "react";
import type {
  AssistantMessage as ActiveMessage,
  Message,
} from "../../chat/messages.ts";
import { CONTENT_ID } from "../../navigation.ts";
import { AssistantMessage } from "./AssistantMessage.tsx";
import { UserMessage } from "./UserMessage.tsx";

interface MessageListProps {
  messages: readonly Message[];
  /** The assistant message that changed last. */
  active: ActiveMessage | null;
  pending: boolean;
  onRetry: (id: number) => void;
}

/** The part of the window in which messages can be seen. */
function visibleBounds(): { top: number; bottom: number } {
  // On short windows the page scrolls instead of the region, so the region can
  // reach past the window.
  const region = document.getElementById(CONTENT_ID)?.getBoundingClientRect();
  return {
    top: Math.max(region?.top ?? 0, 0),
    bottom: Math.min(region?.bottom ?? Infinity, window.innerHeight),
  };
}

export function MessageList({
  messages,
  active,
  pending,
  onRetry,
}: MessageListProps) {
  const activeRef = useRef<HTMLLIElement>(null);
  const hasScrolled = useRef(false);
  const activeId = active?.id;
  const status = active?.status;

  // Follow the conversation when the user asks something or comes back to this
  // view. When a reply arrives, follow only if its placeholder was on screen:
  // otherwise the user is reading earlier messages. Replacing the placeholder
  // does not move its top edge, so that can be checked after the update.
  useLayoutEffect(() => {
    const item = activeRef.current;
    if (item === null) return;
    const { top, bottom } = visibleBounds();
    const rect = item.getBoundingClientRect();
    const wasOnScreen = rect.top >= top && rect.top < bottom;
    if (hasScrolled.current && status !== "pending" && !wasOnScreen) return;
    hasScrolled.current = true;
    // Show a reply too long for the window from its beginning.
    const fits = rect.height <= bottom - top;
    item.scrollIntoView({ block: fits ? "nearest" : "start" });
  }, [activeId, status]);

  return (
    <ol className="space-y-6">
      {messages.map((message) => (
        <li
          key={message.id}
          ref={message.id === activeId ? activeRef : undefined}
          className="scroll-my-4"
        >
          {message.role === "user" ? (
            <UserMessage message={message} />
          ) : (
            <AssistantMessage
              message={message}
              retryBlocked={pending}
              onRetry={() => {
                onRetry(message.id);
              }}
            />
          )}
        </li>
      ))}
    </ol>
  );
}
