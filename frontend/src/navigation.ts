import { useSyncExternalStore } from "react";

export type ViewId = "assistant" | "about";

export interface Destination {
  id: ViewId;
  label: string;
  href: string;
}

/** Only destinations that exist. Add an entry when its view is implemented. */
export const DESTINATIONS: readonly Destination[] = [
  { id: "assistant", label: "Assistant", href: "#/" },
  { id: "about", label: "About", href: "#/about" },
];

/** The element id of the current view's `ScrollRegion`. */
export const CONTENT_ID = "main-content";

/** Moves focus to the current view, so that scrolling keys act on it. */
export function focusContent(): void {
  document.getElementById(CONTENT_ID)?.focus();
}

/** An unknown or empty hash shows the assistant. */
export function viewFromHash(hash: string): ViewId {
  return DESTINATIONS.find(({ href }) => href === hash)?.id ?? "assistant";
}

function subscribe(onChange: () => void): () => void {
  window.addEventListener("hashchange", onChange);
  return () => {
    window.removeEventListener("hashchange", onChange);
  };
}

/** The view named by the URL hash, so links and the back button work. */
export function useCurrentView(): ViewId {
  return useSyncExternalStore(subscribe, () =>
    viewFromHash(window.location.hash),
  );
}
