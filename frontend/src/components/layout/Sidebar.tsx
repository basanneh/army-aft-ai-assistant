import type { ViewId } from "../../navigation.ts";
import { NavLinks } from "./NavLinks.tsx";
import { SourceNote } from "./SourceNote.tsx";

/** Desktop navigation. Below the `lg` breakpoint, `MobileNav` replaces it. */
export function Sidebar({ currentView }: { currentView: ViewId }) {
  return (
    <div className="hidden w-64 shrink-0 flex-col justify-between gap-8 overflow-y-auto border-r border-neutral-200 bg-white p-4 lg:flex">
      <NavLinks currentView={currentView} />
      <SourceNote />
    </div>
  );
}
