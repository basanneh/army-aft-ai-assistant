import { PUBLICATION } from "../../publication.ts";

/** Says which publication the assistant is limited to. */
export function SourceNote() {
  return (
    <div className="border-t border-neutral-200 pt-4 text-sm text-neutral-600">
      <p>Limited to one source</p>
      <p className="mt-1 font-semibold text-brand-800">{PUBLICATION.number}</p>
      <p>{PUBLICATION.title}</p>
    </div>
  );
}
