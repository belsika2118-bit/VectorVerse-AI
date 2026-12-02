import { useEffect, useMemo, useState } from "react";
import axios from "axios";
import { Link } from "react-router";
import { Search } from "lucide-react";
import Card from "../components/common/Card";
import {
  getChunkContext,
  listDocuments,
  listTargets,
  searchDocuments,
} from "../services/documentApi";
import { fetchProviders } from "../services/vectorStoreApi";
import type { ProviderInfo } from "../types/databases";
import type {
  ChunkContext,
  DocSearchHit,
  DocSearchResponse,
  DocumentItem,
  SearchTarget,
} from "../types/documents";
import { getErrorMessage } from "../utils/errors";
import { splitForHighlight } from "../utils/highlight";
import { parseIntStrict } from "../utils/params";

const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500";
const friendly = (err: unknown) =>
  err instanceof Error && !axios.isAxiosError(err) ? err.message : getErrorMessage(err);

const keyOf = (t: SearchTarget) => `${t.provider}/${t.index_name}`;

function Highlighted({ text, query }: { text: string; query: string }) {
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

/** 0 to 1, relative to the best hit of this search (not an absolute quality). */
function relativeCloseness(hit: DocSearchHit, hits: DocSearchHit[], higherIsBetter: boolean): number {
  const scores = hits.map((h) => h.score);
  if (higherIsBetter) {
    const best = Math.max(...scores);
    return best > 0 ? Math.min(1, Math.max(0, hit.score / best)) : 0;
  }
  const best = Math.min(...scores);
  return hit.score <= 0 ? 1 : Math.min(1, best / hit.score);
}

export default function SemanticSearch() {
  const [targets, setTargets] = useState<SearchTarget[]>([]);
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selected, setSelected] = useState("");
  const [query, setQuery] = useState("");
  const [k, setK] = useState("5");
  const [docFilter, setDocFilter] = useState("");
  const [bestPerDoc, setBestPerDoc] = useState(false);

  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<DocSearchResponse | null>(null);
  const [ranQuery, setRanQuery] = useState("");
  const [roundTripMs, setRoundTripMs] = useState(0);
  const [history, setHistory] = useState<string[]>([]);
  const [contexts, setContexts] = useState<Record<number, ChunkContext | "loading">>({});

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      listTargets(controller.signal),
      fetchProviders(controller.signal),
      listDocuments(controller.signal),
    ])
      .then(([targetList, providerList, docList]) => {
        const usable = new Set(
          providerList.filter((p) => p.integrated && p.status === "available").map((p) => p.provider)
        );
        const available = targetList.filter((t) => usable.has(t.provider));
        setTargets(available);
        setProviders(providerList);
        setDocs(docList);
        setSelected((prev) => prev || (available[0] ? keyOf(available[0]) : ""));
      })
      .catch((err) => {
        if (!axios.isCancel(err)) setError(getErrorMessage(err));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, []);

  const target = targets.find((t) => keyOf(t) === selected);
  const filterSupported =
    providers.find((p) => p.provider === target?.provider)?.capabilities?.metadata_filtering === true;
  const docOptions = docs.filter((d) =>
    d.indexed_in.some((t) => t.provider === target?.provider && t.index_name === target?.index_name)
  );

  const handleSearch = async (text = query) => {
    setError(null);
    const trimmed = text.trim();
    if (!target) return setError("Choose an index that contains documents.");
    if (!trimmed) return setError("Type a question or a few words to search for.");
    try {
      const kValue = parseIntStrict(k, "Top-K", 1, 20);
      const where = docFilter && filterSupported ? { doc_id: Number(docFilter) } : {};
      setBusy(true);
      const started = performance.now();
      const response = await searchDocuments(target.provider, target.index_name, trimmed, kValue, where);
      setRoundTripMs(Math.round(performance.now() - started));
      setResult(response);
      setRanQuery(trimmed);
      setContexts({});
      setHistory((prev) => [trimmed, ...prev.filter((q) => q !== trimmed)].slice(0, 8));
    } catch (err) {
      setError(friendly(err));
    } finally {
      setBusy(false);
    }
  };

  const toggleContext = async (hit: DocSearchHit) => {
    const id = hit.chunk_id;
    if (id === null) return;
    if (contexts[id]) {
      setContexts((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
      return;
    }
    setContexts((prev) => ({ ...prev, [id]: "loading" }));
    try {
      const data = await getChunkContext(id, 1, 1);
      setContexts((prev) => ({ ...prev, [id]: data }));
    } catch (err) {
      setContexts((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
      setError(friendly(err));
    }
  };

  const visibleHits = useMemo(() => {
    if (!result) return [];
    if (!bestPerDoc) return result.hits;
    const seen = new Set<number>();
    return result.hits.filter((h) => {
      if (h.document_id === null) return true; // orphans are never hidden
      if (seen.has(h.document_id)) return false;
      seen.add(h.document_id);
      return true;
    });
  }, [result, bestPerDoc]);

  if (loading) return <p className="text-sm text-slate-500">Loading…</p>;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Semantic Search</h2>
        <p className="mt-1 text-slate-600">
          Ask a question and find the passages of your documents that are closest in meaning, even when
          they share no words with it.
        </p>
      </div>

      {error && (
        <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">{error}</p>
      )}

      {targets.length === 0 ? (
        <Card title="Nothing to search yet">
          <ol className="list-decimal space-y-1 pl-5 text-sm text-slate-700">
            <li>Create a vector index in the <Link to="/databases" className="font-medium text-cyan-700 underline">Database Explorer</Link>.</li>
            <li>Upload a document in the <Link to="/documents" className="font-medium text-cyan-700 underline">Document Library</Link>.</li>
            <li>Click <strong>Index</strong> on the document, then come back here.</li>
          </ol>
        </Card>
      ) : (
        <Card title="Search your documents">
          <div className="space-y-4">
            <div className="grid gap-4 md:grid-cols-3">
              <div className="md:col-span-2">
                <label htmlFor="s-target" className="mb-1 block text-sm font-medium text-slate-700">
                  Database and index
                </label>
                <select
                  id="s-target"
                  value={selected}
                  onChange={(e) => {
                    setSelected(e.target.value);
                    setDocFilter("");
                    setResult(null);
                  }}
                  className={inputClass}
                >
                  {targets.map((t) => (
                    <option key={keyOf(t)} value={keyOf(t)}>
                      {t.provider} / {t.index_name} ({t.documents} document{t.documents === 1 ? "" : "s"}, {t.chunks} chunks)
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="s-k" className="mb-1 block text-sm font-medium text-slate-700">Results (1 to 20)</label>
                <input id="s-k" inputMode="numeric" value={k} onChange={(e) => setK(e.target.value)} className={`${inputClass} font-mono`} />
              </div>
            </div>

            <div>
              <label htmlFor="s-doc" className="mb-1 block text-sm font-medium text-slate-700">Limit to one document</label>
              <select
                id="s-doc"
                value={docFilter}
                onChange={(e) => setDocFilter(e.target.value)}
                disabled={!filterSupported}
                className={inputClass}
              >
                <option value="">All documents in this index</option>
                {docOptions.map((d) => (
                  <option key={d.id} value={d.id}>{d.title}</option>
                ))}
              </select>
              {!filterSupported && (
                <p className="mt-1 text-xs text-slate-500">
                  {target?.provider} cannot filter by metadata, so this option is off. ChromaDB, Qdrant and Pinecone can.
                </p>
              )}
            </div>

            <div>
              <label htmlFor="s-query" className="mb-1 block text-sm font-medium text-slate-700">Your question</label>
              <div className="flex gap-2">
                <input
                  id="s-query"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleSearch()}
                  maxLength={2000}
                  placeholder="e.g. How do I end my subscription?"
                  className={inputClass}
                />
                <button
                  type="button"
                  onClick={() => handleSearch()}
                  disabled={busy}
                  className="inline-flex shrink-0 items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60"
                >
                  <Search className="h-4 w-4" aria-hidden="true" />
                  {busy ? "Searching…" : "Search"}
                </button>
              </div>
              <p className="mt-1 text-xs text-slate-500">
                The query is embedded on your machine with the index's own model
                {target ? ` (${target.model_id})` : ""}. Only its vector goes to the database.
              </p>
            </div>

            {history.length > 0 && (
              <div className="flex flex-wrap items-center gap-2" aria-label="Recent searches">
                <span className="text-xs text-slate-500">Recent:</span>
                {history.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => { setQuery(q); handleSearch(q); }}
                    className="max-w-[16rem] truncate rounded-full bg-slate-100 px-3 py-1 text-xs text-slate-700 hover:bg-cyan-50 hover:text-cyan-700"
                  >
                    {q}
                  </button>
                ))}
              </div>
            )}
          </div>
        </Card>
      )}

      {result && (
        <Card title={`Results for "${ranQuery}"`}>
          <div className="space-y-4" aria-live="polite">
            <p className="text-xs text-slate-600">
              Metric: <strong>{result.metric}</strong> ({result.higher_is_better ? "higher score = closer" : "lower score = closer"}).{" "}
              {result.approximate ? "Approximate index. " : "Exact search. "}
              Embedding {result.embed_ms} ms · vector search {result.search_ms} ms · PostgreSQL lookup {result.db_ms} ms ·
              round trip {roundTripMs} ms.
            </p>

            <label className="flex items-center gap-2 text-sm text-slate-700">
              <input type="checkbox" checked={bestPerDoc} onChange={(e) => setBestPerDoc(e.target.checked)} className="h-4 w-4" />
              Show only the best chunk of each document
            </label>

            {visibleHits.length === 0 ? (
              <p className="rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-600">
                No results. The index may be empty or the filter too narrow.
              </p>
            ) : (
              <ol className="space-y-3">
                {visibleHits.map((hit) => {
                  const pct = Math.round(relativeCloseness(hit, result.hits, result.higher_is_better) * 100);
                  const ctx = hit.chunk_id !== null ? contexts[hit.chunk_id] : undefined;
                  return (
                    <li key={hit.vector_record_id} className="rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
                      <div className="flex items-start justify-between gap-3">
                        <div>
                          <p className="text-sm font-semibold text-navy-900">
                            #{hit.rank} {hit.orphan ? "Result without a PostgreSQL row" : hit.document_title}
                          </p>
                          {!hit.orphan && (
                            <p className="text-[11px] text-slate-500">
                              Chunk #{hit.chunk_index} · characters {hit.char_start} to {hit.char_end}
                            </p>
                          )}
                        </div>
                        <span className="shrink-0 font-mono text-xs font-bold text-navy-900">{hit.score.toFixed(4)}</span>
                      </div>

                      <div
                        role="img"
                        aria-label={`Closeness ${pct} percent of the best result of this search`}
                        className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-100"
                      >
                        <div className="h-full rounded-full bg-cyan-500" style={{ width: `${pct}%` }} />
                      </div>

                      <p className="mt-3 whitespace-pre-wrap text-sm text-slate-800">
                        <Highlighted text={hit.text} query={ranQuery} />
                      </p>

                      {hit.orphan ? (
                        <p className="mt-2 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-900">
                          The vector exists, but its chunk is no longer in PostgreSQL. The text shown comes from the
                          vector database. Remove this document from the index or index it again.
                        </p>
                      ) : (
                        <button
                          type="button"
                          onClick={() => toggleContext(hit)}
                          aria-expanded={Boolean(ctx)}
                          className="mt-2 rounded-lg px-3 py-1 text-xs ring-1 ring-slate-300 hover:bg-slate-50"
                        >
                          {ctx ? "Hide context" : "Show context"}
                        </button>
                      )}

                      {ctx === "loading" && <p className="mt-2 text-xs text-slate-500">Loading context…</p>}
                      {ctx && ctx !== "loading" && (
                        <div className="mt-2 space-y-2 rounded-xl bg-slate-50 p-3">
                          <p className="text-[11px] text-slate-500">
                            Chunks around this one, from "{ctx.document_title}" ({ctx.total_chunks} chunks in total).
                            Neighbours can repeat a little text because of the overlap.
                          </p>
                          {ctx.chunks.map((c) => (
                            <p
                              key={c.id}
                              className={`whitespace-pre-wrap rounded-lg p-2 text-sm ${
                                c.is_target ? "bg-white ring-1 ring-cyan-300" : "text-slate-600"
                              }`}
                            >
                              <span className="mr-2 font-mono text-[11px] text-slate-400">#{c.chunk_index}</span>
                              {c.text}
                            </p>
                          ))}
                        </div>
                      )}
                    </li>
                  );
                })}
              </ol>
            )}

            <div className="rounded-xl bg-slate-50 p-4 text-xs text-slate-600">
              <p className="mb-1 font-semibold text-navy-900">How to read this honestly</p>
              <ul className="list-disc space-y-1 pl-5">
                <li>Scores are comparable only within this one search on this one index. They are not probabilities.</li>
                <li>The bar is relative to the best result, not an absolute measure of quality.</li>
                <li>Highlighted words are shared words only. A chunk can match by meaning with none highlighted.</li>
                <li>The index always returns the closest chunks, even for a question the documents cannot answer.</li>
              </ul>
            </div>
          </div>
        </Card>
      )}

      <Card title="Core concepts">
        <div className="divide-y divide-slate-100">
          {[
            {
              title: "Semantic search vs keyword search",
              body: "Keyword search needs your words to appear in the text. Semantic search compares meaning through embeddings, so a paraphrase can match. It can miss exact names, codes and numbers, which keyword search handles well. Phase 13 combines both.",
            },
            {
              title: "What does the score mean?",
              body: "For cosine, the score is the similarity between the query vector and the chunk vector. For Euclidean and Manhattan it is a distance. It is not a probability and there is no universal good value: it depends on the model, the metric and the text.",
            },
            {
              title: "Why does the search always return results?",
              body: "A vector index returns the K nearest vectors, however far away they are. Deciding that nothing is relevant needs a threshold, which you will add and test in Advanced Search.",
            },
            {
              title: "Why show context?",
              body: "A chunk is a fragment of a document. The chunks before and after it restore the surrounding meaning, which matters when the answer starts in one chunk and ends in the next.",
            },
            {
              title: "Does the model understand my language?",
              body: "Only languages it was trained on. An English-only model gives weak results for Tamil text. Pick a multilingual embedding model when you create the index, if your model list has one.",
            },
          ].map((c) => (
            <details key={c.title} className="py-3">
              <summary className="cursor-pointer text-sm font-semibold text-navy-900">{c.title}</summary>
              <p className="mt-2 text-sm text-slate-600">{c.body}</p>
            </details>
          ))}
        </div>
      </Card>
    </div>
  );
}