import type { ReactNode } from "react";

interface Props {
  text: string;
  spans: [number, number][];
}

/** Wraps each [start, end) span in <mark>. Spans from the server are sorted and do not overlap. */
export default function HighlightedText({ text, spans }: Props) {
  const parts: ReactNode[] = [];
  let pos = 0;
  spans.forEach(([start, end], i) => {
    if (start < pos || end > text.length) return; // ignore anything unexpected
    if (start > pos) parts.push(text.slice(pos, start));
    parts.push(
      <mark key={i} className="rounded bg-yellow-200 px-0.5 text-slate-900">
        {text.slice(start, end)}
      </mark>
    );
    pos = end;
  });
  parts.push(text.slice(pos));
  return <p className="whitespace-pre-wrap">{parts}</p>;
}