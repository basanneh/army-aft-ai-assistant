import { useEffect } from "react";
import { AppShell } from "./components/layout/AppShell.tsx";
import { useCurrentView } from "./navigation.ts";
import { AboutView } from "./views/AboutView.tsx";
import { AssistantView } from "./views/AssistantView.tsx";

const APP_NAME = "Army Fitness AI Assistant";

function App() {
  const currentView = useCurrentView();

  useEffect(() => {
    document.title = currentView === "about" ? `About | ${APP_NAME}` : APP_NAME;
  }, [currentView]);

  return (
    <AppShell currentView={currentView}>
      {currentView === "about" ? <AboutView /> : <AssistantView />}
    </AppShell>
  );
}

export default App;
