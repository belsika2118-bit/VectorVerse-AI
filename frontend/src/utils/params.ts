import type { ParamSpec } from "../types/databases";

/** Parse a whole number and enforce a range. Throws an Error with a friendly message. */
export function parseIntStrict(raw: string, label: string, min: number, max: number): number {
  const text = raw.trim();
  if (!/^-?\d+$/.test(text)) throw new Error(`${label} must be a whole number.`);
  const value = Number(text);
  if (value < min || value > max) {
    throw new Error(`${label} must be between ${min} and ${max}.`);
  }
  return value;
}

/** Parse "8, 16 32" into [8, 16, 32]. */
export function parseIntList(
  raw: string,
  label: string,
  min: number,
  max: number,
  maxItems = 8
): number[] {
  const parts = raw.split(/[,\s]+/).filter(Boolean);
  if (parts.length === 0) throw new Error(`${label}: enter at least one number.`);
  if (parts.length > maxItems) throw new Error(`${label}: at most ${maxItems} values.`);
  return parts.map((part) => parseIntStrict(part, label, min, max));
}

export function defaultsFor(specs: ParamSpec[]): Record<string, string> {
  return Object.fromEntries(specs.map((s) => [s.key, String(s.default)]));
}

export function stringifyParams(params: Record<string, number>): Record<string, string> {
  return Object.fromEntries(Object.entries(params).map(([k, v]) => [k, String(v)]));
}

/** Convert the text fields of a parameter form into numbers (throws on bad input). */
export function parseParams(
  specs: ParamSpec[],
  values: Record<string, string>
): Record<string, number> {
  const result: Record<string, number> = {};
  for (const spec of specs) {
    result[spec.key] = parseIntStrict(values[spec.key] ?? "", spec.label, spec.min, spec.max);
  }
  return result;
}