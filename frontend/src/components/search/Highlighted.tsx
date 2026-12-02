import { useMemo } from "react";
import { splitForHighlight } from "../../utils/highlight";

/** Query words are highlighted as plain text nodes: document content cannot inject markup. */
export default function Highlighted({ text, query }: { text: string; query: string }) {
  const parts = useMemo(() => splitForHighlight(text, query), [text, query]);
  return (
    <>
      {parts.map((p, i) =>
        p.match ? (
          <mark key={i} className="rounded bg-amber-100 px-0.5 text-slate-900">{p.text}</mark>
        ) : (
          <span key={i}>{p.text}</span>
        )
      )}
    </>
  );
}