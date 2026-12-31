import { type ReactNode, useEffect, useRef, useState } from "react";
import { CONTENT_ID, focusContent, type ViewId } from "../../navigation.ts";
import { AppHeader } from "./AppHeader.tsx";
import { Sidebar } from "./Sidebar.tsx";

interface AppShellProps {
  currentView: ViewId;
  /** Announced to screen readers in every view. */
  status: string;
  children: ReactNode;
}

/**
 * The frame around every view: header, navigation, main area and disclaimer.
 *
 * It fills the window and each view scrolls its own content. On very short
 * windows (below the `tall` variant in index.css) the whole page scrolls
 * instead, so that the fixed parts cannot squeeze out the content.
 */
export function AppShell({ currentView, status, children }: AppShellProps) {
  const previousView = useRef(currentView);
  const [menuOpen, setMenuOpen] = useState(false);

  // While the menu is open, everything behind it is inert, and a change to the
  // live region would not be announced. Hold it back; closing the menu then
  // announces the latest status, or nothing if it did not change.
  const [announced, setAnnounced] = useState(status);
  if (!menuOpen && announced !== status) setAnnounced(status);

  // Changing the hash does not move focus as loading a page would. Move it to
  // the new view, but leave it alone on first load. This runs after MobileNav's
  // layout effect has closed the drawer, which would otherwise block focus.
  useEffect(() => {
    if (previousView.current === currentView) return;
    previousView.current = currentView;
    focusContent();
  }, [currentView]);

  return (
    <div className="flex min-h-dvh flex-col bg-neutral-50 text-neutral-900 tall:h-dvh">
      <a
        href={`#${CONTENT_ID}`}
        onClick={(event) => {
          // The hash selects the view, so following the link would change it.
          event.preventDefault();
          focusContent();
        }}
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-10 focus:rounded-md focus:bg-white focus:px-4 focus:py-3 focus:font-medium focus:text-brand-900"
      >
        Skip to main content
      </a>

      {/* Always mounted: a live region that appears with its text already in it
          is usually not announced. */}
      <p role="status" className="sr-only">
        {announced}
      </p>

      <AppHeader currentView={currentView} onMenuOpenChange={setMenuOpen} />

      <div className="flex min-h-0 flex-1">
        <Sidebar currentView={currentView} />
        <main className="flex min-w-0 flex-1 flex-col">{children}</main>
      </div>

      <footer className="shrink-0 border-t border-neutral-200 bg-white px-4 py-2 text-center text-xs text-neutral-600">
        Unofficial project. Not affiliated with or endorsed by the U.S. Army or
        the Department of Defense.
      </footer>
    </div>
  );
}
