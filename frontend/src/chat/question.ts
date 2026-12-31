/** The API's limit for `question` (AFT-024). */
export const MAX_QUESTION_CHARS = 1000;

/** Why the API would reject a question. Same names as its error detail codes. */
export type QuestionProblem = "blank" | "too_long" | "invalid_characters";

/** Characters as the API counts them: Unicode code points, not UTF-16 units. */
export function countCharacters(text: string): number {
  return Array.from(text).length;
}

/** What Python's `str.strip()` removes; JavaScript's `trim()` differs. */
function isPythonWhitespace(character: string): boolean {
  return (
    /\p{White_Space}/u.test(character) ||
    (character >= "\x1c" && character <= "\x1f")
  );
}

/** Whether the API would call `text` blank. */
export function isBlank(text: string): boolean {
  return Array.from(text).every(isPythonWhitespace);
}

/**
 * Checks a question against the API's documented rules, without changing it.
 *
 * The API also limits a question to 512 tokens of its embedding model. Only the
 * server can count those, so a question that passes here can still be rejected.
 */
export function checkQuestion(text: string): QuestionProblem | null {
  if (/\p{Surrogate}/u.test(text)) return "invalid_characters";
  if (countCharacters(text) > MAX_QUESTION_CHARS) return "too_long";
  if (isBlank(text)) return "blank";
  if (text.includes("\0")) return "invalid_characters";
  return null;
}
