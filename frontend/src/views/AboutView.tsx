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
            The assistant is in development. The chat is a demonstration:
            replies are simulated, no publication is searched, and nothing you
            enter is sent to a server. Replies are not Army guidance.
          </p>
          <p className="mt-2 max-w-prose">
            Messages are kept only while this page is open. Each question is
            handled on its own, without reference to earlier ones.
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
