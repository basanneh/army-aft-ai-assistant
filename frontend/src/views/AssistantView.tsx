import type { ConversationControls } from "../chat/useConversation.ts";
import { Composer } from "../components/conversation/Composer.tsx";
import { ConversationLayout } from "../components/conversation/ConversationLayout.tsx";
import { EmptyState } from "../components/conversation/EmptyState.tsx";
import { MessageList } from "../components/conversation/MessageList.tsx";
import { focusContent } from "../navigation.ts";

export function AssistantView({
  conversation,
}: {
  conversation: ConversationControls;
}) {
  const { messages, active, pending, demonstration } = conversation;
  return (
    <>
      <h1 className="sr-only">Assistant</h1>
      <ConversationLayout
        composer={
          <Composer
            draft={conversation.draft}
            onDraftChange={conversation.setDraft}
            onSend={conversation.send}
            pending={pending}
            status={conversation.status}
            demonstration={demonstration}
          />
        }
      >
        {messages.length === 0 ? (
          <EmptyState demonstration={demonstration} />
        ) : (
          <MessageList
            messages={messages}
            active={active}
            pending={pending}
            onRetry={(id) => {
              // The button disappears, so put focus somewhere useful first.
              focusContent();
              conversation.retry(id);
            }}
          />
        )}
      </ConversationLayout>
    </>
  );
}
