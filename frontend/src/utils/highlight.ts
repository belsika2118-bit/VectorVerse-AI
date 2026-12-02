const STOP_WORDS = new Set([
  "the", "and", "for", "are", "was", "were", "with", "that", "this", "from", "have", "has",
  "had", "not", "but", "you", "your", "can", "how", "what", "when", "where", "why", "who",
  "into", "than", "then", "its", "our", "out",
]);

export interface TextPart {
  text: string;
  match: boolean;
}

// Letters, combining marks (needed for Tamil and other scripts) and digits.
const WORD = "[\\p{L}\\p{M}\\p{N}]";

/** Words from the query that are worth highlighting. */
export function queryTerms(query: string): string[] {
  const words = query.toLowerCase().match(new RegExp(`${WORD}+`, "gu")) ?? [];
  const useful = words.filter((w) => !STOP_WORDS.has(w) && (w.length >= 3 || /\p{N}/u.test(w)));
  return [...new Set(useful)].slice(0, 20);
}

const escapeRegExp = (value: string) => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/**
 * Split text into plain and highlighted parts. A word is highlighted when it
 * starts with a query term ("cat" highlights "cats"). This is a lexical hint for
 * reading, not the reason the vector matched.
 */
export function splitForHighlight(text: string, query: string): TextPart[] {
  const terms = queryTerms(query);
  if (terms.length === 0) return [{ text, match: false }];
  const pattern = new RegExp(
    `((?<!${WORD})(?:${terms.map(escapeRegExp).join("|")})${WORD}*)`,
    "giu"
  );
  // String.split with one capture group alternates: plain, match, plain, match...
  return text
    .split(pattern)
    .map((part, i) => ({ text: part, match: i % 2 === 1 }))
    .filter((part) => part.text.length > 0);
}