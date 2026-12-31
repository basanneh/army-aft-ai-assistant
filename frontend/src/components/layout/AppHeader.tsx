import type { ViewId } from "../../navigation.ts";
import { MobileNav } from "./MobileNav.tsx";

interface AppHeaderProps {
  currentView: ViewId;
  onMenuOpenChange: (open: boolean) => void;
}

export function AppHeader({ currentView, onMenuOpenChange }: AppHeaderProps) {
  return (
    <header className="flex min-h-16 shrink-0 items-center justify-between gap-4 bg-brand-900 px-4 py-2 text-white lg:px-6">
      <div className="flex flex-col sm:flex-row sm:items-baseline sm:gap-3">
        <p className="text-lg leading-tight font-bold tracking-tight">
          Army Fitness AI Assistant
        </p>
        <p className="text-sm text-brand-200">Unofficial</p>
      </div>
      <MobileNav currentView={currentView} onOpenChange={onMenuOpenChange} />
    </header>
  );
}
