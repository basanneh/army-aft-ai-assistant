import { type ReactNode, useEffect, useRef } from "react";
import type { ViewId } from "../../navigation.ts";
import { AppHeader } from "./AppHeader.tsx";
import { Sidebar } from "./Sidebar.tsx";

interface AppShellProps {
  currentView: ViewId;
  children: ReactNode;
}

/**
 * The frame around every view: header, navigation, main area and disclaimer.
 *
 * It fills the window and each view scrolls its own content. On very short
 * windows (below the `tall` variant in index.css) the whole page scrolls
 * instead, so that the fixed parts cannot squeeze out the content.
 */
export function AppShell({ currentView, children }: AppShellProps) {
  const mainRef = useRef<HTMLElement>(null);
  const previousView = useRef(currentView);

  // Changing the hash does not move focus as loading a page would. Move it to
  // the new view, but leave it alone on first load.
  useEffect(() => {
    if (previousView.current === currentView) return;
    previousView.current = currentView;
    mainRef.current?.focus();
  }, [currentView]);

  return (
    <div className="flex min-h-dvh flex-col bg-neutral-50 text-neutral-900 tall:h-dvh">
      <a
        href="#main-content"
        onClick={(event) => {
          // The hash selects the view, so following the link would change it.
          event.preventDefault();
          mainRef.current?.focus();
        }}
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-10 focus:rounded-md focus:bg-white focus:px-4 focus:py-3 focus:font-medium focus:text-brand-900"
      >
        Skip to main content
      </a>

      <AppHeader currentView={currentView} />

      <div className="flex min-h-0 flex-1">
        <Sidebar currentView={currentView} />
        <main
          ref={mainRef}
          id="main-content"
          tabIndex={-1}
          className="flex min-w-0 flex-1 flex-col outline-none"
        >
          {children}
        </main>
      </div>

      <footer className="shrink-0 border-t border-neutral-200 bg-white px-4 py-2 text-center text-xs text-neutral-600">
        Unofficial project. Not affiliated with or endorsed by the U.S. Army or
        the Department of Defense.
      </footer>
    </div>
  );
}
