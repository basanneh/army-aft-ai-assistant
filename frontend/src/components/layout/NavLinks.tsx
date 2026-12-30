import { DESTINATIONS, type ViewId } from "../../navigation.ts";

interface NavLinksProps {
  currentView: ViewId;
  /** Called when a link is chosen, before the view changes. */
  onNavigate?: () => void;
}

export function NavLinks({ currentView, onNavigate }: NavLinksProps) {
  return (
    <nav aria-label="Main">
      <ul className="space-y-1">
        {DESTINATIONS.map(({ id, label, href }) => (
          <li key={id}>
            <a
              href={href}
              aria-current={id === currentView ? "page" : undefined}
              onClick={onNavigate}
              className="flex min-h-11 items-center rounded-md px-3 font-medium text-neutral-700 hover:bg-brand-50 hover:text-brand-900 aria-[current=page]:bg-brand-100 aria-[current=page]:text-brand-900"
            >
              {label}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}
