import { ScrollRegion } from "../components/layout/ScrollRegion.tsx";
import { PUBLICATION } from "../publication.ts";

export function AboutView() {
  return (
    <ScrollRegion aria-labelledby="about-heading">
      <div className="mx-auto w-full max-w-3xl space-y-8 px-4 py-8 text-neutral-700 sm:px-6 sm:py-12">
        <h1
          id="about-heading"
          className="text-2xl font-bold tracking-tight text-brand-900 sm:text-3xl"
        >
          About this assistant
        </h1>

        <section aria-labelledby="about-status">
          <h2
            id="about-status"
            className="text-lg font-semibold text-brand-800"
          >
            Current status
          </h2>
          <p className="mt-2 max-w-prose">
            The assistant is in development. It searches one publication for
            passages related to your question, and an AI model writes an answer
            from them. Answers can be wrong or incomplete, and they are not
            official Army guidance. Check them against the publication.
          </p>
          <p className="mt-2 max-w-prose">
            Each question is answered on its own. The assistant does not know
            your earlier questions or its earlier answers, so include everything
            a question needs.
          </p>
          <p className="mt-2 max-w-prose">
            Markers such as [Source 1] in an answer refer to passages that were
            given to the AI model. Select one to see the publication, chapter
            and pages it came from. A reference shows where a passage is. It
            does not show that the passage supports the statement, or that the
            statement is correct.
          </p>
        </section>

        <section aria-labelledby="about-data">
          <h2 id="about-data" className="text-lg font-semibold text-brand-800">
            Your questions
          </h2>
          <p className="mt-2 max-w-prose">
            Your question is sent to this application’s server. The server sends
            it, with the passages it found, to Claude, an AI model from
            Anthropic. Do not enter personal, medical or sensitive information.
          </p>
          <p className="mt-2 max-w-prose">
            This page keeps the conversation only while it is open. Reloading
            clears it.
          </p>
        </section>

        <section aria-labelledby="about-source">
          <h2
            id="about-source"
            className="text-lg font-semibold text-brand-800"
          >
            Source and limits
          </h2>
          <p className="mt-2 max-w-prose">
            It is limited to one publication: {PUBLICATION.number},{" "}
            <cite>{PUBLICATION.title}</cite>.
          </p>
          <p className="mt-2 max-w-prose">
            It does not cover Army Fitness Test (AFT) scores or standards, or
            any other publication.
          </p>
        </section>

        <section aria-labelledby="about-disclaimer">
          <h2
            id="about-disclaimer"
            className="text-lg font-semibold text-brand-800"
          >
            Disclaimer
          </h2>
          <p className="mt-2 max-w-prose">
            This is an independent project. It is not an official U.S. Army
            application and is not affiliated with or endorsed by the U.S. Army
            or the Department of Defense. Always refer to official Army
            publications for authoritative guidance.
          </p>
        </section>
      </div>
    </ScrollRegion>
  );
}
