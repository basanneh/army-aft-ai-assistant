function App() {
  return (
    <div className="flex min-h-dvh flex-col bg-neutral-50 text-neutral-900">
      <header className="bg-brand-800 text-white">
        <div className="mx-auto w-full max-w-3xl px-4 py-10 sm:px-6 sm:py-14">
          <p className="text-sm font-semibold tracking-wide text-brand-100 uppercase">
            AFT and H2F study assistant
          </p>
          <h1 className="mt-2 text-3xl font-bold tracking-tight sm:text-4xl">
            Army Fitness AI Assistant
          </h1>
          <p className="mt-4 max-w-2xl text-base text-brand-50 sm:text-lg">
            An AI assistant being built to answer questions about the Army
            Fitness Test (AFT) and Holistic Health and Fitness (H2F), with
            answers cited to the source publications.
          </p>
        </div>
      </header>

      <main className="mx-auto w-full max-w-3xl flex-1 px-4 py-8 sm:px-6 sm:py-12">
        <div className="grid gap-4 sm:grid-cols-2">
          <section
            aria-labelledby="frontend-status"
            className="rounded-lg border border-neutral-200 bg-white p-5 shadow-sm"
          >
            <h2
              id="frontend-status"
              className="text-lg font-semibold text-brand-800"
            >
              Frontend status
            </h2>
            <p className="mt-2 text-neutral-700">
              <span className="font-semibold text-neutral-900">
                Initialized.
              </span>{" "}
              React, TypeScript, Vite and Tailwind CSS are configured.
            </p>
          </section>

          <section
            aria-labelledby="backend-integration"
            className="rounded-lg border border-neutral-200 bg-white p-5 shadow-sm"
          >
            <h2
              id="backend-integration"
              className="text-lg font-semibold text-brand-800"
            >
              Backend integration
            </h2>
            <p className="mt-2 text-neutral-700">
              Planned for a future sprint. This page does not connect to any
              server yet.
            </p>
          </section>
        </div>
      </main>

      <footer className="border-t border-neutral-200 bg-white">
        <div className="mx-auto w-full max-w-3xl px-4 py-6 text-sm text-neutral-600 sm:px-6">
          <p>
            <strong className="font-semibold text-neutral-800">
              Disclaimer:
            </strong>{" "}
            This is an independent project. It is not an official U.S. Army
            application and is not affiliated with or endorsed by the U.S. Army
            or the Department of Defense. Always refer to official Army
            publications for authoritative guidance.
          </p>
        </div>
      </footer>
    </div>
  );
}

export default App;
