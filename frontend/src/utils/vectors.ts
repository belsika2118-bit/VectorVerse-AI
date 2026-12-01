export const MAX_DIMENSIONS = 100;

const NUMBER_PATTERN = /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i;

export interface ParsedVector {
  values: number[];
  error: string | null;
}

/** Turn text like "3, 4" or "[3 4]" into numbers, with a friendly error message. */
export function parseVector(text: string): ParsedVector {
  const cleaned = text.replace(/[[\]()]/g, "").trim();
  if (!cleaned) return { values: [], error: "Enter at least one number." };

  const tokens = cleaned.split(/[,\s]+/).filter(Boolean);
  if (tokens.length > MAX_DIMENSIONS) {
    return { values: [], error: `At most ${MAX_DIMENSIONS} numbers are allowed.` };
  }

  const values: number[] = [];
  for (const token of tokens) {
    if (!NUMBER_PATTERN.test(token)) {
      return { values: [], error: `"${token}" is not a number.` };
    }
    values.push(Number(token));
  }
  return { values, error: null };
}

export function formatNumber(x: number): string {
  return Number(x.toPrecision(6)).toString();
}

export function formatVector(values: number[]): string {
  const shown = values.slice(0, 10).map(formatNumber).join(", ");
  return values.length > 10 ? `[${shown}, …]` : `[${shown}]`;
}