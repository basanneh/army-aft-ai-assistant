/** The question input. Disabled until chat is implemented (FE-003). */
export function Composer() {
  return (
    <form aria-label="Ask a question">
      <label
        htmlFor="question"
        className="block text-sm font-medium text-neutral-800"
      >
        Your question
      </label>
      <div className="mt-2 flex items-stretch gap-2">
        <textarea
          id="question"
          name="question"
          rows={1}
          disabled
          aria-describedby="composer-status"
          className="min-h-11 min-w-0 flex-1 resize-none rounded-md border border-neutral-400 bg-white px-3 py-2 disabled:border-neutral-300 disabled:bg-neutral-100"
        />
        <button
          type="submit"
          disabled
          className="min-h-11 rounded-md bg-brand-800 px-5 font-medium text-white disabled:bg-neutral-200 disabled:text-neutral-600"
        >
          Ask
        </button>
      </div>
      <p id="composer-status" className="mt-2 text-sm text-neutral-600">
        Chat is not available yet.
      </p>
    </form>
  );
}
