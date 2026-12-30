import { PUBLICATION } from "../publication.ts";

export function AboutView() {
  return (
    // Focusable so that the keyboard can scroll it in every browser.
    <section
      aria-labelledby="about-heading"
      tabIndex={0}
      className="min-h-0 flex-1 -outline-offset-2 tall:overflow-y-auto"
    >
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
            The assistant is in development. This version shows the application
            layout only: it does not answer questions, connect to a server or
            store anything you enter.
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
    </section>
  );
}
