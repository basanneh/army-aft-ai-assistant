import { useEffect } from "react";
import type { AnswerService } from "./chat/answerService.ts";
import { createApiAnswerService } from "./chat/apiAnswerService.ts";
import { useConversation } from "./chat/useConversation.ts";
import { AppShell } from "./components/layout/AppShell.tsx";
import { useCurrentView } from "./navigation.ts";
import { AboutView } from "./views/AboutView.tsx";
import { AssistantView } from "./views/AssistantView.tsx";

const APP_NAME = "Army Fitness AI Assistant";
const apiAnswerService = createApiAnswerService();

interface AppProps {
  /** Where answers come from. The API, unless something else is passed. */
  answerService?: AnswerService;
}

function App({ answerService = apiAnswerService }: AppProps) {
  const currentView = useCurrentView();
  // Held here, above the views, so that visiting About keeps the conversation
  // and any request in progress.
  const conversation = useConversation(answerService);

  useEffect(() => {
    document.title = currentView === "about" ? `About | ${APP_NAME}` : APP_NAME;
  }, [currentView]);

  return (
    <AppShell currentView={currentView} status={conversation.status}>
      {currentView === "about" ? (
        <AboutView />
      ) : (
        <AssistantView conversation={conversation} />
      )}
    </AppShell>
  );
}

export default App;
