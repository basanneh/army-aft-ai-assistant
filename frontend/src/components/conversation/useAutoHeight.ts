import { type RefObject, useLayoutEffect } from "react";

/** Sets the height that fits the text. The CSS min and max heights still apply. */
function fitHeight(textarea: HTMLTextAreaElement): void {
  // The box must shrink for scrollHeight to report less than its current
  // height. Hold the row's height meanwhile, or the conversation above would
  // briefly grow and lose its scroll position.
  const row = textarea.parentElement;
  if (row !== null) row.style.height = `${String(row.offsetHeight)}px`;
  textarea.style.height = "auto";
  const borders = textarea.offsetHeight - textarea.clientHeight;
  textarea.style.height = `${String(textarea.scrollHeight + borders)}px`;
  if (row !== null) row.style.height = "";
}

/**
 * Grows and shrinks a textarea with its text in browsers without
 * `field-sizing: content`, such as Firefox 128. Elsewhere it does nothing.
 */
export function useAutoHeight(
  ref: RefObject<HTMLTextAreaElement | null>,
  text: string,
): void {
  useLayoutEffect(() => {
    const textarea = ref.current;
    if (textarea === null || CSS.supports("field-sizing", "content")) return;
    const fit = () => {
      fitHeight(textarea);
    };
    fit();
    // A narrower window wraps the text onto more lines.
    window.addEventListener("resize", fit);
    return () => {
      window.removeEventListener("resize", fit);
    };
  }, [ref, text]);
}
