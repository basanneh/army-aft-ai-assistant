import { Composer } from "../components/conversation/Composer.tsx";
import { ConversationLayout } from "../components/conversation/ConversationLayout.tsx";
import { EmptyState } from "../components/conversation/EmptyState.tsx";

export function AssistantView() {
  return (
    <>
      <h1 className="sr-only">Assistant</h1>
      <ConversationLayout composer={<Composer />}>
        <EmptyState />
      </ConversationLayout>
    </>
  );
}
