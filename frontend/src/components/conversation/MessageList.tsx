import { useRef } from "react";
import type {
  AssistantMessage as ActiveMessage,
  Message,
} from "../../chat/messages.ts";
import { AssistantMessage } from "./AssistantMessage.tsx";
import { useFollowConversation } from "./useFollowConversation.ts";
import { UserMessage } from "./UserMessage.tsx";

interface MessageListProps {
  messages: readonly Message[];
  /** The assistant message that changed last. */
  active: ActiveMessage | null;
  pending: boolean;
  onRetry: (id: number) => void;
}

export function MessageList({
  messages,
  active,
  pending,
  onRetry,
}: MessageListProps) {
  const activeRef = useRef<HTMLLIElement>(null);
  const activeId = active?.id;
  useFollowConversation(activeRef, active, messages.at(-1)?.id === activeId);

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
