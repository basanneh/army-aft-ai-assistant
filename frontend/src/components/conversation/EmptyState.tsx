import { PUBLICATION } from "../../publication.ts";

/** Shown while the conversation has no messages. */
export function EmptyState({ demonstration }: { demonstration: boolean }) {
  return (
    <div>
      <h2 className="text-2xl font-bold tracking-tight text-balance text-brand-900 sm:text-3xl">
        Questions about Army drills and exercises
      </h2>
      <p className="mt-3 max-w-prose text-neutral-700">
        {demonstration
          ? "You can try the chat, but replies are simulated: nothing is searched, and they are not Army guidance."
          : "Each question is answered by an AI model from passages found in one publication. Answers can be wrong, so check them against the publication."}
      </p>
      <dl className="mt-8 divide-y divide-neutral-200 border-y border-neutral-200">
        <div className="grid gap-1 py-4 sm:grid-cols-[8rem_1fr] sm:gap-4">
          <dt className="font-semibold text-brand-800">Source</dt>
          <dd className="text-neutral-700">
            {PUBLICATION.number}, <cite>{PUBLICATION.title}</cite>
          </dd>
        </div>
        <div className="grid gap-1 py-4 sm:grid-cols-[8rem_1fr] sm:gap-4">
          <dt className="font-semibold text-brand-800">Not covered</dt>
          <dd className="text-neutral-700">
            Army Fitness Test (AFT) scores and standards, and all other
            publications
          </dd>
        </div>
        <div className="grid gap-1 py-4 sm:grid-cols-[8rem_1fr] sm:gap-4">
          <dt className="font-semibold text-brand-800">Memory</dt>
          <dd className="text-neutral-700">
            None. Each question is answered on its own, so include everything it
            needs. Reloading the page clears the conversation.
          </dd>
        </div>
      </dl>
    </div>
  );
}
