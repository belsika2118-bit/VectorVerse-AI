import { useEffect, useMemo, useState } from "react";
import axios from "axios";
import { Link } from "react-router";
import { Search } from "lucide-react";
import Card from "../components/common/Card";
import Highlighted from "../components/search/Highlighted";
import { listDocuments, listTargets } from "../services/documentApi";
import { advancedSearch } from "../services/searchApi";
import { fetchProviders, listIndexes } from "../services/vectorStoreApi";
import type { IndexInfo, ProviderInfo } from "../types/databases";
import type {
  AdvancedSearchBody,
  AdvancedSearchResponse,
  DocumentItem,
  SearchMode,
  SearchTarget,
} from "../types/documents";
import { getErrorMessage } from "../utils/errors";
import { parseIntStrict } from "../utils/params";

const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500";
const friendly = (err: unknown) =>
  err instanceof Error && !axios.isAxiosError(err) ? err.message : getErrorMessage(err);
const keyOf = (t: SearchTarget) => `${t.provider}/${t.index_name}`;

const MODES: { id: SearchMode; label: string; hint: string }[] = [
  { id: "vector", label: "Vector", hint: "Meaning: embeddings and nearest neighbours." },
  { id: "keyword", label: "Keyword", hint: "Words: PostgreSQL full-text search." },
  { id: "hybrid", label: "Hybrid", hint: "Both, merged with Reciprocal Rank Fusion." },
];

/** Where do the vector candidates sit, and where is the threshold? */
function ScoreStrip({
  scores,
  threshold,
  higherIsBetter,
}: {
  scores: number[];
  threshold: number | null;
  higherIsBetter: boolean;
}) {
  if (scores.length === 0) return null;
  const all = threshold !== null ? [...scores, threshold] : scores;
  const min = Math.min(...all);
  const max = Math.max(...all);
  const span = max - min || 1;
  const x = (v: number) => 20 + ((v - min) / span) * 560;
  return (
    <figure>
      <svg
        viewBox="0 0 600 70"
        role="img"
        aria-label={`Vector candidate scores from ${min.toFixed(3)} to ${max.toFixed(3)}${
          threshold !== null ? `, threshold at ${threshold}` : ""
        }`}
        className="w-full"
      >
        <line x1="20" y1="35" x2="580" y2="35" stroke="#cbd5e1" strokeWidth="2" />
        {scores.map((s, i) => (
          <circle key={i} cx={x(s)} cy="35" r="5" fill="#06b6d4" fillOpacity="0.6" />
        ))}
        {threshold !== null && (
          <g>
            <line x1={x(threshold)} y1="10" x2={x(threshold)} y2="60" stroke="#e11d48" strokeWidth="2" strokeDasharray="4 3" />
            <text x={x(threshold)} y="8" fontSize="10" textAnchor="middle" fill="#e11d48">threshold</text>
          </g>
        )}
        <text x="20" y="68" fontSize="10" fill="#64748b">{min.toFixed(3)}</text>
        <text x="580" y="68" fontSize="10" textAnchor="end" fill="#64748b">{max.toFixed(3)}</text>
      </svg>
      <figcaption className="text-[11px] text-slate-500">
        Each dot is one vector candidate. {higherIsBetter ? "Dots to the right are closer." : "Dots to the left are closer."}{" "}
        Look for a gap between the relevant cluster and the rest, and place the threshold in the gap.
      </figcaption>
    </figure>
  );
}

export default function AdvancedSearch() {
  const [targets, setTargets] = useState<SearchTarget[]>([]);
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [indexInfos, setIndexInfos] = useState<IndexInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selected, setSelected] = useState("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [alpha, setAlpha] = useState(0.5);
  const [k, setK] = useState("5");
  const [thresholdText, setThresholdText] = useState("");
  const [docIds, setDocIds] = useState<Set<number>>(new Set());
  const [language, setLanguage] = useState<"english" | "simple">("english");
  const [rerank, setRerank] = useState(false);
  const [query, setQuery] = useState("");

  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<AdvancedSearchResponse | null>(null);
  const [ranQuery, setRanQuery] = useState("");
  const [usedThreshold, setUsedThreshold] = useState<number | null>(null);
  const [compare, setCompare] = useState<Record<string, AdvancedSearchResponse> | null>(null);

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

  useEffect(() => {
    if (!target) return;
    const controller = new AbortController();
    listIndexes(target.provider, controller.signal)
      .then(setIndexInfos)
      .catch((err) => {
        if (!axios.isCancel(err)) setError(getErrorMessage(err));
      });
    return () => controller.abort();
  }, [target?.provider]); // eslint-disable-line react-hooks/exhaustive-deps

  const indexInfo = indexInfos.find((i) => i.name === target?.index_name);
  const filterSupported =
    providers.find((p) => p.provider === target?.provider)?.capabilities?.metadata_filtering === true;
  const docOptions = docs.filter((d) =>
    d.indexed_in.some((t) => t.provider === target?.provider && t.index_name === target?.index_name)
  );
  const preFilter = docIds.size === 1 && filterSupported;

  const buildBody = (searchMode: SearchMode, withRerank: boolean): AdvancedSearchBody => {
    if (!target) throw new Error("Choose an index that contains documents.");
    if (!query.trim()) throw new Error("Type a question or a few words to search for.");
    const kValue = parseIntStrict(k, "Results", 1, 20);
    let threshold: number | null = null;
    if (thresholdText.trim() !== "") {
      threshold = Number(thresholdText);
      if (!Number.isFinite(threshold)) throw new Error("The score threshold must be a number.");
    }
    return {
      provider: target.provider,
      index_name: target.index_name,
      query: query.trim(),
      mode: searchMode,
      k: kValue,
      alpha,
      score_threshold: searchMode === "keyword" ? null : threshold,
      doc_ids: [...docIds],
      keyword_language: language,
      rerank: withRerank,
    };
  };

  const handleSearch = async () => {
    setError(null);
    try {
      const body = buildBody(mode, rerank);
      setBusy(true);
      setResult(await advancedSearch(body));
      setRanQuery(body.query);
      setUsedThreshold(body.score_threshold);
    } catch (err) {
      setError(friendly(err));
    } finally {
      setBusy(false);
    }
  };

  const handleCompare = async () => {
    setError(null);
    try {
      const bodies = (["vector", "keyword", "hybrid"] as SearchMode[]).map((m) => buildBody(m, false));
      setBusy(true);
      const responses: Record<string, AdvancedSearchResponse> = {};
      for (const body of bodies) responses[body.mode] = await advancedSearch(body);
      setCompare(responses);
    } catch (err) {
      setError(friendly(err));
    } finally {
      setBusy(false);
    }
  };

  const toggleDoc = (id: number) =>
    setDocIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  const compareRows = useMemo(() => {
    if (!compare) return null;
    const modes = ["vector", "keyword", "hybrid"];
    const count = new Map<number, number>();
    for (const m of modes) {
      for (const hit of compare[m]?.hits ?? []) {
        if (hit.chunk_id !== null) count.set(hit.chunk_id, (count.get(hit.chunk_id) ?? 0) + 1);
      }
    }
    const rows = Math.max(...modes.map((m) => compare[m]?.hits.length ?? 0));
    return { modes, count, rows };
  }, [compare]);

  if (loading) return <p className="text-sm text-slate-500">Loading…</p>;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Advanced Search</h2>
        <p className="mt-1 text-slate-600">
          Combine meaning and keywords, cut weak results with a threshold, limit the search to chosen
          documents, and let a reranker reorder the best candidates.
        </p>
      </div>

      {error && (
        <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">{error}</p>
      )}

      {targets.length === 0 ? (
        <Card title="Nothing to search yet">
          <p className="text-sm text-slate-700">
            Index a document first: see the{" "}
            <Link to="/documents" className="font-medium text-cyan-700 underline">Document Library</Link>.
          </p>
        </Card>
      ) : (
        <Card title="1. Configure the search">
          <div className="space-y-5">
            <div>
              <label htmlFor="a-target" className="mb-1 block text-sm font-medium text-slate-700">Database and index</label>
              <select
                id="a-target"
                value={selected}
                onChange={(e) => {
                  setSelected(e.target.value);
                  setDocIds(new Set());
                  setResult(null);
                  setCompare(null);
                }}
                className={inputClass}
              >
                {targets.map((t) => (
                  <option key={keyOf(t)} value={keyOf(t)}>
                    {t.provider} / {t.index_name} ({t.documents} documents, {t.chunks} chunks)
                  </option>
                ))}
              </select>
            </div>

            <fieldset>
              <legend className="mb-2 text-sm font-semibold text-navy-900">Search mode</legend>
              <div className="grid gap-2 sm:grid-cols-3">
                {MODES.map((m) => (
                  <label
                    key={m.id}
                    className={`cursor-pointer rounded-xl p-3 text-sm ring-1 ${
                      mode === m.id ? "bg-navy-900 text-white ring-navy-900" : "bg-white ring-slate-300 hover:bg-slate-50"
                    }`}
                  >
                    <input type="radio" name="mode" value={m.id} checked={mode === m.id} onChange={() => setMode(m.id)} className="sr-only" />
                    <span className="block font-semibold">{m.label}</span>
                    <span className={`block text-xs ${mode === m.id ? "text-cyan-200" : "text-slate-500"}`}>{m.hint}</span>
                  </label>
                ))}
              </div>
            </fieldset>

            {mode === "hybrid" && (
              <div>
                <label htmlFor="a-alpha" className="mb-1 block text-sm font-medium text-slate-700">
                  Weight: keywords {Math.round((1 - alpha) * 100)}% · vectors {Math.round(alpha * 100)}%
                </label>
                <input id="a-alpha" type="range" min={0} max={1} step={0.05} value={alpha} onChange={(e) => setAlpha(Number(e.target.value))} className="w-full" />
                <p className="mt-1 text-xs text-slate-500">
                  Fusion uses ranks, not scores: each method adds weight / (60 + rank) for a result. Results found by both methods rise to the top.
                </p>
              </div>
            )}

            <div className="grid gap-4 sm:grid-cols-3">
              <div>
                <label htmlFor="a-k" className="mb-1 block text-sm font-medium text-slate-700">Results (1 to 20)</label>
                <input id="a-k" inputMode="numeric" value={k} onChange={(e) => setK(e.target.value)} className={`${inputClass} font-mono`} />
              </div>
              <div>
                <label htmlFor="a-threshold" className="mb-1 block text-sm font-medium text-slate-700">Score threshold (optional)</label>
                <input
                  id="a-threshold"
                  inputMode="decimal"
                  value={thresholdText}
                  onChange={(e) => setThresholdText(e.target.value)}
                  disabled={mode === "keyword"}
                  placeholder="e.g. 0.35"
                  className={`${inputClass} font-mono`}
                />
                <p className="mt-1 text-[11px] text-slate-500">
                  {mode === "keyword"
                    ? "Thresholds apply to vector scores."
                    : indexInfo
                      ? indexInfo.higher_is_better
                        ? `${indexInfo.metric}: keeps vector results with a score at or above this.`
                        : `${indexInfo.metric}: keeps vector results with a distance at or below this.`
                      : "Applies to vector results."}
                </p>
              </div>
              <div>
                <label htmlFor="a-lang" className="mb-1 block text-sm font-medium text-slate-700">Keyword language</label>
                <select id="a-lang" value={language} onChange={(e) => setLanguage(e.target.value as "english" | "simple")} className={inputClass} disabled={mode === "vector"}>
                  <option value="english">English (word stemming)</option>
                  <option value="simple">Simple (no stemming, any language)</option>
                </select>
              </div>
            </div>

            <fieldset>
              <legend className="mb-1 text-sm font-semibold text-navy-900">Limit to documents</legend>
              {docOptions.length === 0 ? (
                <p className="text-xs text-slate-500">No documents in this index.</p>
              ) : (
                <div className="flex flex-wrap gap-3">
                  {docOptions.map((d) => (
                    <label key={d.id} className="flex items-center gap-2 text-sm text-slate-700">
                      <input type="checkbox" checked={docIds.has(d.id)} onChange={() => toggleDoc(d.id)} className="h-4 w-4" />
                      {d.title}
                    </label>
                  ))}
                </div>
              )}
              {docIds.size > 0 && (
                <p className="mt-2 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-600">
                  {preFilter
                    ? "Pre-filter: the database restricts the search to this document, so you can still get a full set of results."
                    : "Post-filter: the vector search runs first and the other documents are removed afterwards, so you may get fewer results than requested. (A single document on a database that can filter is a pre-filter.)"}
                </p>
              )}
            </fieldset>

            <label className="flex items-start gap-2 text-sm text-slate-700">
              <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} className="mt-0.5 h-4 w-4" />
              <span>
                Rerank the best candidates with a cross-encoder
                <span className="block text-xs text-slate-500">
                  Slower and more precise. English model. The first use downloads it (internet needed).
                </span>
              </span>
            </label>

            <div>
              <label htmlFor="a-query" className="mb-1 block text-sm font-medium text-slate-700">Your question</label>
              <div className="flex flex-wrap gap-2">
                <input
                  id="a-query"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleSearch()}
                  maxLength={2000}
                  className={`${inputClass} flex-1`}
                />
                <button type="button" onClick={handleSearch} disabled={busy} className="inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60">
                  <Search className="h-4 w-4" aria-hidden="true" />
                  {busy ? "Searching…" : "Search"}
                </button>
                <button type="button" onClick={handleCompare} disabled={busy} className="rounded-lg px-4 py-2 text-sm font-medium text-navy-900 ring-1 ring-slate-300 hover:bg-slate-50 disabled:opacity-60">
                  Compare all three modes
                </button>
              </div>
            </div>
          </div>
        </Card>
      )}

      {result && (
        <Card title={`2. Results for "${ranQuery}" (${result.mode})`}>
          <div className="space-y-4" aria-live="polite">
            <ul className="grid gap-x-6 gap-y-1 text-xs text-slate-600 sm:grid-cols-2">
              {result.mode !== "keyword" && (
                <li>
                  Vector candidates: <strong>{result.vector_candidates}</strong> ({result.metric},{" "}
                  {result.approximate ? "approximate" : "exact"})
                  {result.vector_dropped_by_threshold > 0 && <> · dropped by threshold: <strong>{result.vector_dropped_by_threshold}</strong></>}
                  {result.filtered_out > 0 && <> · removed by the document filter: <strong>{result.filtered_out}</strong></>}
                </li>
              )}
              {result.mode !== "vector" && (
                <li>Keyword matches: <strong>{result.keyword_candidates}</strong> (engine: {result.keyword_engine})</li>
              )}
              <li>Document filter: <strong>{result.filter_mode}</strong></li>
              {result.reranked && <li>Reranked with {result.reranker_model}</li>}
              <li>
                Embedding {result.timings.embed_ms} ms · vector {result.timings.vector_ms} ms · keyword{" "}
                {result.timings.keyword_ms} ms · PostgreSQL {result.timings.db_ms} ms · rerank {result.timings.rerank_ms} ms
              </li>
            </ul>

            {result.warnings.length > 0 && (
              <ul role="alert" className="list-disc space-y-1 rounded-xl bg-amber-50 p-4 pl-8 text-xs text-amber-900">
                {result.warnings.map((w, i) => (<li key={i}>{w}</li>))}
              </ul>
            )}

            {result.mode !== "keyword" && result.vector_scores.length > 0 && result.higher_is_better !== null && (
              <div className="rounded-xl bg-slate-50 p-4">
                <p className="mb-1 text-sm font-semibold text-navy-900">Score distribution of the vector candidates</p>
                <ScoreStrip scores={result.vector_scores} threshold={usedThreshold} higherIsBetter={result.higher_is_better} />
                {result.threshold_rule && <p className="mt-1 text-xs text-slate-600">{result.threshold_rule}</p>}
              </div>
            )}

            {result.hits.length === 0 ? (
              <p className="rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-600">
                No results. This is a valid answer: nothing passed the threshold, the filter or the keyword match.
              </p>
            ) : (
              <ol className="space-y-3">
                {result.hits.map((hit) => (
                  <li key={`${hit.chunk_id ?? hit.vector_record_id}-${hit.rank}`} className="rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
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
                    </div>
                    <div className="mt-2 flex flex-wrap gap-1.5 text-[11px]">
                      {hit.vector_rank !== null && (
                        <span className="rounded-full bg-cyan-50 px-2 py-0.5 font-mono text-cyan-800">
                          vector #{hit.vector_rank} · {hit.vector_score}
                        </span>
                      )}
                      {hit.keyword_rank !== null && (
                        <span className="rounded-full bg-emerald-50 px-2 py-0.5 font-mono text-emerald-800">
                          keyword #{hit.keyword_rank} · {hit.keyword_score}
                        </span>
                      )}
                      {hit.fused_score !== null && (
                        <span className="rounded-full bg-slate-100 px-2 py-0.5 font-mono text-slate-700">fused {hit.fused_score}</span>
                      )}
                      {hit.rerank_score !== null && hit.rank_before_rerank !== null && (
                        <span className="rounded-full bg-violet-50 px-2 py-0.5 font-mono text-violet-800">
                          reranker: #{hit.rank_before_rerank} → #{hit.rank} · {hit.rerank_score}
                        </span>
                      )}
                    </div>
                    <p className="mt-3 whitespace-pre-wrap text-sm text-slate-800">
                      <Highlighted text={hit.text} query={ranQuery} />
                    </p>
                  </li>
                ))}
              </ol>
            )}

            <div className="rounded-xl bg-slate-50 p-4 text-xs text-slate-600">
              <p className="mb-1 font-semibold text-navy-900">How to read this honestly</p>
              <ul className="list-disc space-y-1 pl-5">
                <li>A badge shows where each method ranked this chunk. A chunk without a badge was not found by that method.</li>
                <li>The threshold applies to vector scores before fusion. Keyword matches are kept.</li>
                <li>Reranker scores are not probabilities and cannot be compared with vector scores.</li>
                <li>Empty results are a feature: they mean nothing passed your rules.</li>
              </ul>
            </div>
          </div>
        </Card>
      )}

      {compare && compareRows && (
        <Card title="3. The three modes side by side (no reranking)">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] text-left text-sm">
              <caption className="sr-only">Top results of vector, keyword and hybrid search for the same query</caption>
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-500">
                  <th scope="col" className="py-2">Rank</th>
                  {compareRows.modes.map((m) => (
                    <th key={m} scope="col" className="py-2 capitalize">{m}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Array.from({ length: compareRows.rows }, (_, i) => (
                  <tr key={i} className="border-b border-slate-100 align-top">
                    <th scope="row" className="py-2 font-mono text-xs">#{i + 1}</th>
                    {compareRows.modes.map((m) => {
                      const hit = compare[m]?.hits[i];
                      const shared = hit?.chunk_id != null && (compareRows.count.get(hit.chunk_id) ?? 0) > 1;
                      return (
                        <td key={m} className="py-2 pr-3">
                          {hit ? (
                            <span className={`inline-block rounded-lg px-2 py-1 text-xs ${shared ? "bg-cyan-50 text-cyan-900" : "bg-slate-50 text-slate-700"}`}>
                              {hit.document_title ?? "orphan"} · chunk {hit.chunk_index ?? "?"}
                            </span>
                          ) : (
                            <span className="text-xs text-slate-400">none</span>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-xs text-slate-500">
            Highlighted cells are chunks that appear in more than one mode. Differences between the columns are exactly what hybrid search tries to combine.
          </p>
        </Card>
      )}

      <Card title="Core concepts">
        <div className="divide-y divide-slate-100">
          {[
            {
              title: "Why hybrid search?",
              body: "Vector search finds paraphrases but can miss exact words such as names, codes and numbers. Keyword search finds exact words but misses paraphrases. Hybrid search runs both and merges the rankings, so each covers the other's blind spot.",
            },
            {
              title: "Reciprocal Rank Fusion",
              body: "Vector scores and keyword scores are on different scales, so they cannot be added. RRF uses only ranks: each method gives a result weight / (60 + rank). A result that both methods rank highly gets the most.",
            },
            {
              title: "Score thresholds",
              body: "A threshold drops results that are not close enough. The right value depends on the model, the metric and your data, so look at the score distribution of real queries before choosing one. Too high hides good answers, too low lets noise through.",
            },
            {
              title: "Pre-filter and post-filter",
              body: "A pre-filter restricts the search inside the database, so you still get a full set of results. A post-filter removes results after the search, so you may get too few. FAISS can only post-filter. ChromaDB, Qdrant and Pinecone can pre-filter.",
            },
            {
              title: "Reranking",
              body: "Retrieval is fast and approximate. A cross-encoder then reads the query together with each of the best candidates and scores them jointly, which is slower but more precise. It improves the order, but it cannot find a chunk that retrieval missed.",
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