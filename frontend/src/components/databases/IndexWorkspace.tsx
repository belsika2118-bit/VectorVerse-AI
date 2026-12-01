import { useCallback, useEffect, useState } from "react";
import axios from "axios";
import { Plus, RefreshCw, Search, Trash2 } from "lucide-react";
import {
  addRecords,
  deleteIndex,
  deleteRecords,
  listRecords,
  rebuildIndex,
  searchIndex,
} from "../../services/vectorStoreApi";
import type {
  FaissCapabilities,
  IndexInfo,
  IndexType,
  RecordListResponse,
  SearchResponse,
} from "../../types/databases";
import { getErrorMessage } from "../../utils/errors";
import { defaultsFor, parseIntStrict, parseParams, stringifyParams } from "../../utils/params";
import Card from "../common/Card";
import ParamInputs from "./ParamInputs";

const PAGE_SIZE = 10;
const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500";
const primaryButton =
  "inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60";

interface IndexWorkspaceProps {
  provider: string;
  info: IndexInfo;
  capabilities: FaissCapabilities;
  onChanged: () => void;
  onDeleted: () => void;
}

export default function IndexWorkspace({
  provider,
  info,
  capabilities,
  onChanged,
  onDeleted,
}: IndexWorkspaceProps) {
  const typeInfo = capabilities.index_types.find((t) => t.id === info.index_type);
  const searchSpec = typeInfo?.params.find((p) => p.stage === "search");

  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // add records
  const [addText, setAddText] = useState("");
  const [addTag, setAddTag] = useState("");
  const [addBusy, setAddBusy] = useState(false);

  // search
  const [query, setQuery] = useState("");
  const [k, setK] = useState("5");
  const [searchParam, setSearchParam] = useState(
    searchSpec ? String(info.params[searchSpec.key] ?? searchSpec.default) : ""
  );
  const [searchBusy, setSearchBusy] = useState(false);
  const [result, setResult] = useState<SearchResponse | null>(null);

  // records
  const [offset, setOffset] = useState(0);
  const [records, setRecords] = useState<RecordListResponse | null>(null);
  const [selected, setSelected] = useState<Set<string>>(new Set());

  // rebuild
  const typeFor = useCallback(
    (id: IndexType) => capabilities.index_types.find((t) => t.id === id),
    [capabilities]
  );
  const valuesFor = (id: IndexType) =>
    id === info.index_type ? stringifyParams(info.params) : defaultsFor(typeFor(id)?.params ?? []);
  const [rbType, setRbType] = useState<IndexType>(info.index_type);
  const [rbValues, setRbValues] = useState<Record<string, string>>(valuesFor(info.index_type));
  const [rbBusy, setRbBusy] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    listRecords(provider, info.name, offset, PAGE_SIZE, controller.signal)
      .then(setRecords)
      .catch((err) => {
        if (!axios.isCancel(err)) setError(getErrorMessage(err));
      });
    return () => controller.abort();
  }, [provider, info.name, info.count, offset]);

  const handleAdd = async () => {
    setError(null);
    setNotice(null);
    const lines = addText.split("\n").map((l) => l.trim()).filter(Boolean);
    if (lines.length === 0) return setError("Enter at least one text (one per line).");
    if (lines.length > 50) return setError("Add at most 50 records at a time.");
    if (lines.some((l) => l.length > 2000)) return setError("Each text can have at most 2000 characters.");
    const tag = addTag.trim();
    const metadata = tag ? { tag } : {};

    setAddBusy(true);
    try {
      const response = await addRecords(
        provider,
        info.name,
        lines.map((text) => ({ text, metadata }))
      );
      setAddText("");
      setNotice(
        `Added ${response.added_ids.length} record(s). Embedding took ${response.embed_ms} ms, indexing ${response.index_ms} ms.`
      );
      onChanged();
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setAddBusy(false);
    }
  };

  const handleSearch = async () => {
    setError(null);
    setNotice(null);
    if (!query.trim()) return setError("Enter a search query.");
    try {
      const kValue = parseIntStrict(k, "Top-K", 1, 50);
      const params = searchSpec
        ? { [searchSpec.key]: parseIntStrict(searchParam, searchSpec.label, searchSpec.min, searchSpec.max) }
        : {};
      setSearchBusy(true);
      setResult(await searchIndex(provider, info.name, query.trim(), kValue, params));
    } catch (err) {
      setError(err instanceof Error && !axios.isAxiosError(err) ? err.message : getErrorMessage(err));
    } finally {
      setSearchBusy(false);
    }
  };

  const handleDeleteSelected = async () => {
    setError(null);
    setNotice(null);
    try {
      const response = await deleteRecords(provider, info.name, [...selected]);
      setSelected(new Set());
      setOffset(0);
      setNotice(
        `Deleted ${response.deleted} record(s). The index was rebuilt without them (${response.count} left).`
      );
      onChanged();
    } catch (err) {
      setError(getErrorMessage(err));
    }
  };

  const handleRebuild = async () => {
    setError(null);
    setNotice(null);
    try {
      const specs = typeFor(rbType)?.params ?? [];
      const params = parseParams(specs, rbValues);
      setRbBusy(true);
      await rebuildIndex(provider, info.name, rbType, params);
      setResult(null);
      setNotice(`Rebuilt as ${typeFor(rbType)?.label ?? rbType}.`);
      onChanged();
    } catch (err) {
      setError(err instanceof Error && !axios.isAxiosError(err) ? err.message : getErrorMessage(err));
    } finally {
      setRbBusy(false);
    }
  };

  const handleDeleteIndex = async () => {
    if (!window.confirm(`Delete the index "${info.name}" and all its records? This cannot be undone.`)) {
      return;
    }
    try {
      await deleteIndex(provider, info.name);
      onDeleted();
    } catch (err) {
      setError(getErrorMessage(err));
    }
  };

  const toggle = (id: string) =>
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  const rbSpecs = typeFor(rbType)?.params ?? [];
  const allowedRebuildTypes = capabilities.index_types.filter((t) => t.metrics.includes(info.metric));

  return (
    <div className="space-y-6">
      {(notice || error) && (
        <div aria-live="polite">
          {notice && (
            <p role="status" className="rounded-lg bg-emerald-50 px-3 py-2 text-sm text-emerald-800">
              {notice}
            </p>
          )}
          {error && (
            <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">
              {error}
            </p>
          )}
        </div>
      )}

      <Card title={`Index: ${info.name}`}>
        <dl className="grid gap-x-6 gap-y-2 text-sm sm:grid-cols-2 lg:grid-cols-3">
          <div><dt className="text-xs text-slate-500">Index type</dt><dd className="font-medium">{typeInfo?.label ?? info.index_type}</dd></div>
          <div><dt className="text-xs text-slate-500">Metric</dt><dd className="font-medium">{info.metric} ({info.higher_is_better ? "higher is better" : "lower is better"})</dd></div>
          <div><dt className="text-xs text-slate-500">Records</dt><dd className="font-medium">{info.count}</dd></div>
          <div><dt className="text-xs text-slate-500">Dimension (from model output)</dt><dd className="font-medium">{info.dimension}</dd></div>
          <div className="sm:col-span-2"><dt className="text-xs text-slate-500">Embedding model</dt><dd className="break-all font-mono text-xs">{info.model_id}</dd></div>
          <div><dt className="text-xs text-slate-500">Parameters</dt><dd className="font-mono text-xs">{Object.keys(info.params).length ? Object.entries(info.params).map(([key, v]) => `${key}=${v}`).join(", ") : "none"}</dd></div>
          <div><dt className="text-xs text-slate-500">Vector data size</dt><dd className="font-medium">{(info.vector_bytes / 1024).toFixed(1)} KB</dd></div>
          <div><dt className="text-xs text-slate-500">Trained</dt><dd className="font-medium">{info.index_type === "ivf" ? (info.is_trained ? "yes" : "not yet") : "not needed"}</dd></div>
        </dl>
        <ul className="mt-4 list-disc space-y-1 rounded-xl bg-cyan-50 p-4 pl-8 text-xs text-slate-700">
          {info.notes.map((note, i) => (
            <li key={i}>{note}</li>
          ))}
        </ul>
      </Card>

      <div className="grid gap-6 xl:grid-cols-2">
        <Card title="Add records">
          <div className="space-y-3">
            <div>
              <label htmlFor="add-text" className="mb-1 block text-sm font-medium text-slate-700">
                Texts (one per line, up to 50)
              </label>
              <textarea
                id="add-text"
                rows={6}
                value={addText}
                onChange={(e) => setAddText(e.target.value)}
                placeholder={"A kitten naps on the couch\nStock prices dropped sharply today"}
                className={inputClass}
              />
            </div>
            <div>
              <label htmlFor="add-tag" className="mb-1 block text-sm font-medium text-slate-700">
                Tag for this batch (optional metadata)
              </label>
              <input
                id="add-tag"
                value={addTag}
                onChange={(e) => setAddTag(e.target.value)}
                placeholder="e.g. animals"
                maxLength={200}
                className={inputClass}
              />
              <p className="mt-1 text-xs text-slate-500">
                Stored next to each record. FAISS cannot filter by metadata, so it is for inspection only.
              </p>
            </div>
            <button type="button" onClick={handleAdd} disabled={addBusy} className={primaryButton}>
              <Plus className="h-4 w-4" aria-hidden="true" />
              {addBusy ? "Embedding and adding…" : "Embed and add"}
            </button>
          </div>
        </Card>

        <Card title="Search">
          <div className="space-y-3">
            <div>
              <label htmlFor="search-query" className="mb-1 block text-sm font-medium text-slate-700">
                Query
              </label>
              <input
                id="search-query"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && handleSearch()}
                className={inputClass}
              />
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="search-k" className="mb-1 block text-xs font-medium text-slate-700">
                  Top-K (1 to 50)
                </label>
                <input id="search-k" inputMode="numeric" value={k} onChange={(e) => setK(e.target.value)} className={`${inputClass} font-mono`} />
              </div>
              {searchSpec && (
                <div>
                  <label htmlFor="search-param" className="mb-1 block text-xs font-medium text-slate-700">
                    {searchSpec.label} ({searchSpec.min} to {searchSpec.max})
                  </label>
                  <input id="search-param" inputMode="numeric" value={searchParam} onChange={(e) => setSearchParam(e.target.value)} className={`${inputClass} font-mono`} />
                </div>
              )}
            </div>
            <button type="button" onClick={handleSearch} disabled={searchBusy} className={primaryButton}>
              <Search className="h-4 w-4" aria-hidden="true" />
              {searchBusy ? "Searching…" : "Search"}
            </button>

            {result && (
              <div className="space-y-2" aria-live="polite">
                <p className="text-xs text-slate-600">
                  Metric: <strong>{result.metric}</strong> ({result.higher_is_better ? "higher score = closer" : "lower score = closer"}).{" "}
                  {result.approximate ? "Approximate index. " : "Exact search. "}
                  Index search took <strong>{result.search_ms} ms</strong>; embedding the query took {result.embed_ms} ms.
                  {Object.keys(result.params_used).length > 0 && (
                    <> Used {Object.entries(result.params_used).map(([key, v]) => `${key}=${v}`).join(", ")}.</>
                  )}
                </p>
                {result.hits.length === 0 ? (
                  <p className="rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-500">No results. The index may be empty.</p>
                ) : (
                  <ol className="space-y-2">
                    {result.hits.map((hit) => (
                      <li key={hit.record_id} className="rounded-xl bg-slate-50 p-3 text-sm">
                        <div className="flex items-start justify-between gap-3">
                          <span><strong className="text-navy-900">#{hit.rank}</strong> {hit.text}</span>
                          <span className="shrink-0 font-mono text-xs font-bold text-navy-900">{hit.score.toFixed(4)}</span>
                        </div>
                        <p className="mt-1 text-[11px] text-slate-500">
                          id {hit.record_id}
                          {Object.entries(hit.metadata).map(([key, v]) => ` · ${key}: ${String(v)}`)}
                        </p>
                      </li>
                    ))}
                  </ol>
                )}
              </div>
            )}
          </div>
        </Card>
      </div>

      <Card
        title="Records and metadata"
        action={
          <button
            type="button"
            onClick={handleDeleteSelected}
            disabled={selected.size === 0}
            className="inline-flex items-center gap-1.5 rounded-lg bg-red-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-red-700 disabled:opacity-50"
          >
            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
            Delete selected ({selected.size})
          </button>
        }
      >
        {!records || records.total === 0 ? (
          <p className="rounded-xl border border-dashed border-slate-300 bg-slate-50 px-4 py-6 text-center text-sm text-slate-500">
            No records yet. Add some above.
          </p>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[560px] text-left text-sm">
                <caption className="sr-only">Records stored in the index</caption>
                <thead>
                  <tr className="border-b border-slate-200 text-xs text-slate-500">
                    <th scope="col" className="w-8 py-2"><span className="sr-only">Select</span></th>
                    <th scope="col" className="py-2">ID</th>
                    <th scope="col" className="py-2">Text</th>
                    <th scope="col" className="py-2">Metadata</th>
                    <th scope="col" className="py-2">Vector (first 6 values)</th>
                  </tr>
                </thead>
                <tbody>
                  {records.items.map((item) => (
                    <tr key={item.id} className="border-b border-slate-100 align-top">
                      <td className="py-2">
                        <input
                          type="checkbox"
                          aria-label={`Select record ${item.id}`}
                          checked={selected.has(item.id)}
                          onChange={() => toggle(item.id)}
                        />
                      </td>
                      <td className="py-2 font-mono text-xs">{item.id}</td>
                      <td className="py-2 pr-3">{item.text}</td>
                      <td className="py-2 pr-3 text-xs text-slate-600">
                        {Object.keys(item.metadata).length
                          ? Object.entries(item.metadata).map(([key, v]) => `${key}: ${String(v)}`).join(", ")
                          : "none"}
                      </td>
                      <td className="py-2 font-mono text-[11px] text-slate-600">[{item.vector_preview.join(", ")}, …]</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="mt-3 flex items-center justify-between text-xs text-slate-600">
              <span>
                Showing {records.offset + 1} to {Math.min(records.offset + PAGE_SIZE, records.total)} of {records.total}
              </span>
              <span className="flex gap-2">
                <button type="button" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))} className="rounded-lg px-3 py-1 ring-1 ring-slate-300 disabled:opacity-50">Previous</button>
                <button type="button" disabled={offset + PAGE_SIZE >= records.total} onClick={() => setOffset(offset + PAGE_SIZE)} className="rounded-lg px-3 py-1 ring-1 ring-slate-300 disabled:opacity-50">Next</button>
              </span>
            </div>
            {info.metric === "cosine" && (
              <p className="mt-2 text-[11px] text-slate-500">
                For the cosine metric, stored vectors are L2-normalized, so you see the normalized values.
              </p>
            )}
          </>
        )}
      </Card>

      <Card title="Rebuild or delete this index">
        <div className="space-y-4">
          <p className="text-sm text-slate-600">
            Rebuilding keeps all records and builds a different index over the same vectors. Try Flat, then HNSW,
            then IVF, and compare how the search behaves.
          </p>
          <div>
            <label htmlFor="rb-type" className="mb-1 block text-sm font-medium text-slate-700">Index type</label>
            <select
              id="rb-type"
              value={rbType}
              onChange={(e) => {
                const next = e.target.value as IndexType;
                setRbType(next);
                setRbValues(valuesFor(next));
              }}
              className={inputClass}
            >
              {allowedRebuildTypes.map((t) => (
                <option key={t.id} value={t.id}>{t.label}</option>
              ))}
            </select>
            <p className="mt-1 text-xs text-slate-500">
              Only index types that support the {info.metric} metric are listed.
            </p>
          </div>
          <ParamInputs
            idPrefix="rb"
            specs={rbSpecs}
            values={rbValues}
            onChange={(key, value) => setRbValues((prev) => ({ ...prev, [key]: value }))}
          />
          <div className="flex flex-wrap gap-3">
            <button type="button" onClick={handleRebuild} disabled={rbBusy} className={primaryButton}>
              <RefreshCw className={`h-4 w-4 ${rbBusy ? "animate-spin" : ""}`} aria-hidden="true" />
              {rbBusy ? "Rebuilding…" : "Rebuild index"}
            </button>
            <button
              type="button"
              onClick={handleDeleteIndex}
              className="inline-flex items-center gap-2 rounded-lg bg-white px-4 py-2 text-sm font-medium text-red-700 ring-1 ring-red-300 hover:bg-red-50"
            >
              <Trash2 className="h-4 w-4" aria-hidden="true" />
              Delete index
            </button>
          </div>
        </div>
      </Card>
    </div>
  );
}