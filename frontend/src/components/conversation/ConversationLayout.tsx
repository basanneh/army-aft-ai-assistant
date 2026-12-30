import type { ReactNode } from "react";

interface ConversationLayoutProps {
  /** The messages, or an empty state. Scrolls independently. */
  children: ReactNode;
  /** The question input, kept below the messages. */
  composer: ReactNode;
}

export function ConversationLayout({
  children,
  composer,
}: ConversationLayoutProps) {
  return (
    <>
      {/* Focusable so that the keyboard can scroll it in every browser. */}
      <section
        aria-label="Conversation"
        tabIndex={0}
        className="min-h-0 flex-1 -outline-offset-2 tall:overflow-y-auto"
      >
        <div className="mx-auto w-full max-w-3xl px-4 py-8 sm:px-6 sm:py-12">
          {children}
        </div>
      </section>
      <div className="shrink-0 border-t border-neutral-200 bg-white">
        <div className="mx-auto w-full max-w-3xl px-4 py-4 sm:px-6">
          {composer}
        </div>
      </div>
    </>
  );
}
