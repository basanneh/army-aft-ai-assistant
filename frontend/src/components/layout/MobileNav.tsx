import { useEffect, useLayoutEffect, useRef } from "react";
import type { ViewId } from "../../navigation.ts";
import { NavLinks } from "./NavLinks.tsx";
import { SourceNote } from "./SourceNote.tsx";

/** Tailwind's `lg` breakpoint, where the sidebar replaces the drawer. */
const DESKTOP_QUERY = "(min-width: 64rem)";

interface MobileNavProps {
  currentView: ViewId;
  onOpenChange: (open: boolean) => void;
}

/**
 * Menu button and navigation drawer for small screens.
 *
 * The drawer is a native modal `<dialog>`: the browser moves focus into it,
 * makes the page behind it inert, closes it on Escape and returns focus to the
 * menu button.
 */
export function MobileNav({ currentView, onOpenChange }: MobileNavProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const close = () => dialogRef.current?.close();

  // The view can also change without a drawer link, for example with the Back
  // button. Closing returns focus to the menu button, so this is a layout
  // effect: those finish before AppShell's effect focuses the new view.
  useLayoutEffect(() => {
    dialogRef.current?.close();
  }, [currentView]);

  // Widening the window (or rotating a tablet) with the drawer open would
  // otherwise leave a modal over the desktop layout.
  useEffect(() => {
    const desktop = window.matchMedia(DESKTOP_QUERY);
    const onChange = () => {
      if (desktop.matches) dialogRef.current?.close();
    };
    desktop.addEventListener("change", onChange);
    return () => {
      desktop.removeEventListener("change", onChange);
    };
  }, []);

  return (
    <div className="lg:hidden">
      <button
        type="button"
        aria-haspopup="dialog"
        onClick={() => {
          dialogRef.current?.showModal();
          onOpenChange(true);
        }}
        className="min-h-11 rounded-md border border-brand-300 px-4 font-medium text-white hover:bg-brand-800"
      >
        Menu
      </button>

      <dialog
        ref={dialogRef}
        aria-label="Menu"
        // Fires for every way of closing, after the page behind is usable again.
        // It arrives late enough that the drawer may have been reopened.
        onClose={(event) => {
          onOpenChange(event.currentTarget.open);
        }}
        onClick={(event) => {
          // The panel fills the dialog, so only the backdrop hits it directly.
          if (event.target === event.currentTarget) close();
        }}
        className="m-0 h-dvh max-h-none w-72 max-w-[85vw] overscroll-contain bg-white text-neutral-900 shadow-xl transition-transform duration-200 backdrop:bg-brand-950/60 motion-reduce:transition-none starting:open:-translate-x-full"
      >
        <div className="flex min-h-full flex-col gap-4 p-4">
          <button
            type="button"
            onClick={close}
            className="min-h-11 self-end rounded-md border border-neutral-400 px-4 font-medium text-neutral-800 hover:bg-neutral-100"
          >
            Close
          </button>
          <div className="flex flex-1 flex-col justify-between gap-8">
            <NavLinks currentView={currentView} onNavigate={close} />
            <SourceNote />
          </div>
        </div>
      </dialog>
    </div>
  );
}
