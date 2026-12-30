import type { ComponentProps } from "react";
import { CONTENT_ID } from "../../navigation.ts";

/**
 * The scrolling content of a view. Each view renders exactly one.
 *
 * It is also where the skip link and view changes put focus: scrolling keys act
 * on the focused element and its ancestors, so focusing `<main>` around it
 * would not scroll it. Name it with `aria-label` or `aria-labelledby`.
 */
export function ScrollRegion({
  children,
  ...label
}: Pick<
  ComponentProps<"section">,
  "aria-label" | "aria-labelledby" | "children"
>) {
  return (
    <section
      {...label}
      id={CONTENT_ID}
      tabIndex={0}
      className="min-h-0 flex-1 -outline-offset-2 tall:overflow-y-auto"
    >
      {children}
    </section>
  );
}
