import { useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";
import { Search } from "lucide-react";
import Card from "../components/common/Card";
import HighlightedText from "../components/common/HighlightedText";
import { getChunkContext, listDocuments, searchDocuments } from "../services/documentApi";
import { fetchProviders, listIndexes } from "../services/vectorStoreApi";
import type { IndexInfo, ProviderInfo } from "../types/databases";
import type { ChunkContextResponse, DocSearchResponse, DocumentItem } from "../types/documents";
import { getErrorMessage } from "../utils/errors";
import { parseIntStrict } from "../utils/params";

const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500";
const primaryButton =
  "inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60";

const friendly = (err: unknown) =>
  err instanceof Error && !axios.isAxiosError(err) ? err.message : getErrorMessage(err);

export default function SemanticSearch() {
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [indexes, setIndexes] = useState<IndexInfo[]>([]);
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [provider, setProvider] = useState("");
  const [indexName, setIndexName] = useState("");
  const [docFilter, setDocFilter] = useState("");
  const [query, setQuery] = useState("");
  const [k, setK] = useState("5");

  const [result, setResult] = useState<DocSearchResponse | null>(null);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [contexts, setContexts] = useState<Record<string, ChunkContextResponse>>({});
  const requestId = useRef(0);

  useEffect(() => {
    const controller = new AbortController();
    fetchProviders(controller.signal)
      .then((list) => {
        const usable = list.filter((p) => p.integrated && p.status === "available");
        setProviders(usable);
        setProvider((prev) => prev || usable[0]?.provider || "");
      })
      .catch((err) => {
        if (!axios.isCancel(err)) setError(getErrorMessage(err));
      });
    listDocuments(controller.signal)
      .then(setDocs)
      .catch((err) => {
        if (!axios.isCancel(err)) setError(getErrorMessage(err));
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!provider) return;
    const controller = new AbortController();
    listIndexes(provider, controller.signal)
      .then((list) => {
        setIndexes(list);
        setIndexName((prev) => (list.some((i) => i.name === prev) ? prev : list[0]?.name ?? ""));
      })
      .catch((err) => {
        if (!axios.isCancel(err)) setError(getErrorMessage(err));
      });
    return () => controller.abort();
  }, [provider]);

  // A different database or index means the old results no longer apply.
  useEffect(() => {
    setResult(null);
    setContexts({});
    setDocFilter("");
  }, [provider, indexName]);

  const docsInIndex = useMemo(
    () =>
      docs.filter((d) =>
        d.indexed_in.some((t) => t.provider === provider && t.index_name === indexName)
      ),
    [docs, provider, indexName]
  );
  const filterSupported = provider !== "faiss";

  const handleSearch = async (event: React.FormEvent) => {
    event.preventDefault();
    setError(null);
    if (!provider || !indexName) return setError("Choose a database and an index first.");
    if (!query.trim()) return setError("Type a question or a phrase to search for.");
    let limit: number;
    try {
      limit = parseIntStrict(k, "Results", 1, 50);
    } catch (err) {
      return setError(friendly(err));
    }
    const where = filterSupported && docFilter ? { doc_id: Number(docFilter) } : {};
    const id = ++requestId.current;
    setSearching(true);
    try {
      const response = await searchDocuments(provider, indexName, query.trim(), limit, where);
      if (id !== requestId.current) return; // a newer search already started
      setResult(response);
      setContexts({});
    } catch (err) {
      if (id === requestId.current) setError(friendly(err));
    } finally {
      if (id === requestId.current) setSearching(false);
    }
  };

  const toggleContext = async (chunkId: number, key: string) => {
    if (contexts[key]) {
      setContexts(({ [key]: _removed, ...rest }) => rest);
      return;
    }
    try {
      const ctx = await getChunkContext(chunkId, 1, 1);
      setContexts((prev) => ({ ...prev, [key]: ctx }));
    } catch (err) {
      setError(friendly(err));
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Semantic Search</h2>
        <p className="mt-1 text-slate-600">
          Ask a question in your own words. The query is embedded, the vector database finds the closest
          chunks, and PostgreSQL tells you which document and position each chunk came from.
        </p>
      </div>

      <div aria-live="polite">
        {error && (
          <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">{error}</p>
        )}
      </div>

      <Card title="Search">
        <form onSubmit={handleSearch} className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="s-provider" className="mb-1 block text-sm font-medium text-slate-700">Database</label>
              <select id="s-provider" value={provider} onChange={(e) => setProvider(e.target.value)} className={inputClass}>
                {providers.map((p) => (
                  <option key={p.provider} value={p.provider}>{p.label}</option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="s-index" className="mb-1 block text-sm font-medium text-slate-700">Index</label>
              <select id="s-index" value={indexName} onChange={(e) => setIndexName(e.target.value)} className={inputClass}>
                {indexes.length === 0 && <option value="">No indexes yet</option>}
                {indexes.map((i) => (
                  <option key={i.name} value={i.name}>{i.name} ({i.metric}, {i.count} records)</option>
                ))}
              </select>
            </div>
          </div>

          <div>
            <label htmlFor="s-query" className="mb-1 block text-sm font-medium text-slate-700">Query</label>
            <input
              id="s-query"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              maxLength={2000}
              placeholder="For example: what happens to the stock market when interest rates rise?"
              className={inputClass}
            />
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="s-doc" className="mb-1 block text-sm font-medium text-slate-700">Only this document</label>
              <select
                id="s-doc"
                value={docFilter}
                onChange={(e) => setDocFilter(e.target.value)}
                disabled={!filterSupported}
                className={`${inputClass} disabled:bg-slate-100`}
              >
                <option value="">All documents in this index</option>
                {docsInIndex.map((d) => (
                  <option key={d.id} value={d.id}>{d.title}</option>
                ))}
              </select>
              {!filterSupported && (
                <p className="mt-1 text-xs text-slate-500">
                  FAISS cannot filter by metadata. Use Chroma, Qdrant or Pinecone for this.
                </p>
              )}
            </div>
            <div>
              <label htmlFor="s-k" className="mb-1 block text-sm font-medium text-slate-700">Number of results (1 to 50)</label>
              <input id="s-k" inputMode="numeric" value={k} onChange={(e) => setK(e.target.value)} className={`${inputClass} font-mono`} />
            </div>
          </div>

          {provider === "pinecone" && (
            <p role="note" className="rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-900">
              Pinecone is a cloud service. Your query text is embedded here, and the vector is sent to Pinecone.
            </p>
          )}

          <button type="submit" disabled={searching || !indexName} className={primaryButton}>
            <Search className="h-4 w-4" aria-hidden="true" />
            {searching ? "Searching…" : "Search"}
          </button>
        </form>
      </Card>

      {result && (
        <Card title={`Results for "${result.query}"`}>
          <p className="mb-3 text-xs text-slate-600">
            {result.hits.length} result(s). Metric: {result.metric} (
            {result.higher_is_better ? "higher score is better" : "lower score is better"}
            {result.approximate ? ", approximate search" : ", exact search"}). Embedding {result.embed_ms} ms,
            vector search {result.search_ms} ms, PostgreSQL join {result.db_ms} ms.
          </p>

          {result.hits.length === 0 ? (
            <p className="rounded-xl border border-dashed border-slate-300 bg-slate-50 px-4 py-6 text-center text-sm text-slate-500">
              Nothing found. Is a document indexed in this index? Check the Document Library.
            </p>
          ) : (
            <ol className="space-y-3">
              {result.hits.map((hit) => {
                const key = hit.vector_record_id;
                const ctx = contexts[key];
                return (
                  <li key={key} className="rounded-xl border border-slate-200 p-4">
                    <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
                      <span className="rounded-full bg-navy-900 px-2 py-0.5 font-medium text-white">#{hit.rank}</span>
                      <span className="font-mono text-slate-700">score {hit.score.toFixed(4)}</span>
                      {hit.orphan ? (
                        <span className="rounded-full bg-amber-100 px-2 py-0.5 text-amber-900">
                          orphan: no PostgreSQL row for this vector
                        </span>
                      ) : (
                        <span className="text-slate-600">
                          <span className="font-medium text-navy-900">{hit.document_title}</span> · chunk{" "}
                          {hit.chunk_index} · characters {hit.char_start} to {hit.char_end}
                        </span>
                      )}
                    </div>

                    <div className="text-sm">
                      <HighlightedText text={hit.text} spans={hit.highlights} />
                    </div>
                    {hit.highlights.length === 0 && (
                      <p className="mt-2 text-xs text-slate-500">
                        No query word appears here. This chunk matched by meaning, not by words.
                      </p>
                    )}

                    {!hit.orphan && hit.chunk_id !== null && (
                      <div className="mt-3">
                        <button
                          type="button"
                          onClick={() => toggleContext(hit.chunk_id as number, key)}
                          aria-expanded={Boolean(ctx)}
                          className="rounded-lg px-3 py-1 text-xs ring-1 ring-slate-300 hover:bg-slate-50"
                        >
                          {ctx ? "Hide context" : "Show context"}
                        </button>
                        {ctx && (
                          <ol className="mt-2 space-y-2">
                            {ctx.items.map((c) => (
                              <li
                                key={c.id}
                                className={`rounded-lg p-3 text-sm ${
                                  c.id === ctx.focus_chunk_id ? "bg-cyan-50 ring-1 ring-cyan-200" : "bg-slate-50"
                                }`}
                              >
                                <p className="mb-1 text-[11px] text-slate-500">
                                  chunk {c.chunk_index} · characters {c.char_start} to {c.char_end}
                                  {c.id === ctx.focus_chunk_id ? " · the result" : ""}
                                </p>
                                <p className="whitespace-pre-wrap">{c.text}</p>
                              </li>
                            ))}
                          </ol>
                        )}
                      </div>
                    )}
                  </li>
                );
              })}
            </ol>
          )}
        </Card>
      )}

      <Card title="Core concepts">
        <div className="divide-y divide-slate-100">
          {[
            {
              title: "Why can a result have no highlighted word?",
              body: "The search compares meanings, not words. A chunk about 'felines' can answer a question about 'cats'. Highlighting only marks the words that happen to be shared.",
            },
            {
              title: "What does the score mean?",
              body: "It depends on the metric. For cosine and dot product a higher score is closer. For L2 it is a distance, so lower is closer. The results line above always says which one you are looking at.",
            },
            {
              title: "Why a PostgreSQL join after the search?",
              body: "The vector database only knows ids and a little metadata. The chunk_id in that metadata lets us load the full chunk, its document title and its character range from PostgreSQL.",
            },
            {
              title: "Why show neighbouring chunks?",
              body: "Chunks are cut at fixed sizes, so a good answer may start in the previous chunk or finish in the next. Context shows the surrounding text. With overlap, a few words repeat between neighbours.",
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