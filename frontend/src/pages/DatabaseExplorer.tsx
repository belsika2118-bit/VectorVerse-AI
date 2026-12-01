import { useCallback, useEffect, useState } from "react";
import axios from "axios";
import { Database } from "lucide-react";
import Card from "../components/common/Card";
import StatusPill from "../components/common/StatusPill";
import IndexWorkspace from "../components/databases/IndexWorkspace";
import ParamInputs from "../components/databases/ParamInputs";
import { databaseConcepts } from "../content/databaseConcepts";
import { fetchEmbeddingModels } from "../services/api";
import { createIndex, fetchProviders, listIndexes } from "../services/vectorStoreApi";
import type { ModelInfo } from "../types/embeddings";
import type { IndexInfo, IndexType, ProviderInfo } from "../types/databases";
import type { MetricId } from "../types/similarity";
import { getErrorMessage } from "../utils/errors";
import { defaultsFor, parseParams } from "../utils/params";

const NAME_RE = /^[a-z0-9][a-z0-9_-]{0,49}$/;
const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500";

export default function DatabaseExplorer() {
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [indexes, setIndexes] = useState<IndexInfo[]>([]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // create form
  const [name, setName] = useState("my-index");
  const [modelId, setModelId] = useState("");
  const [metric, setMetric] = useState<MetricId>("cosine");
  const [indexType, setIndexType] = useState<IndexType>("flat");
  const [paramValues, setParamValues] = useState<Record<string, string>>({});
  const [creating, setCreating] = useState(false);

  const faiss = providers.find((p) => p.provider === "faiss");
  const caps = faiss?.capabilities ?? null;
  const faissReady = faiss?.status === "available";
  const typeInfo = caps?.index_types.find((t) => t.id === indexType);
  const allowedTypes = caps?.index_types.filter((t) => t.metrics.includes(metric)) ?? [];

  const refreshIndexes = useCallback(async (signal?: AbortSignal) => {
    try {
      setIndexes(await listIndexes("faiss", signal));
    } catch (err) {
      if (!axios.isCancel(err)) setError(getErrorMessage(err));
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const [providerData, modelData] = await Promise.all([
          fetchProviders(controller.signal),
          fetchEmbeddingModels(controller.signal),
        ]);
        setProviders(providerData);
        setModels(modelData.models);
        setModelId(modelData.default_model_id);
        const flat = providerData
          .find((p) => p.provider === "faiss")
          ?.capabilities?.index_types.find((t) => t.id === "flat");
        setParamValues(defaultsFor(flat?.params ?? []));
        if (providerData.find((p) => p.provider === "faiss")?.status === "available") {
          await refreshIndexes(controller.signal);
        }
      } catch (err) {
        if (!axios.isCancel(err)) setError(getErrorMessage(err));
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    load();
    return () => controller.abort();
  }, [refreshIndexes]);

  const chooseType = (next: IndexType) => {
    setIndexType(next);
    setParamValues(defaultsFor(caps?.index_types.find((t) => t.id === next)?.params ?? []));
  };

  const chooseMetric = (next: MetricId) => {
    setMetric(next);
    const supported = caps?.index_types.filter((t) => t.metrics.includes(next)) ?? [];
    if (!supported.some((t) => t.id === indexType) && supported[0]) chooseType(supported[0].id);
  };

  const handleCreate = async () => {
    setError(null);
    if (!NAME_RE.test(name)) {
      return setError("Name: lowercase letters, digits, '-' and '_' only (1 to 50 characters).");
    }
    try {
      const params = parseParams(typeInfo?.params ?? [], paramValues);
      setCreating(true);
      await createIndex("faiss", {
        name,
        model_id: modelId || null,
        metric,
        index_type: indexType,
        params,
      });
      await refreshIndexes();
      setSelected(name);
    } catch (err) {
      setError(err instanceof Error && !axios.isAxiosError(err) ? err.message : getErrorMessage(err));
    } finally {
      setCreating(false);
    }
  };

  const selectedInfo = indexes.find((i) => i.name === selected);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Vector Database Explorer</h2>
        <p className="mt-1 text-slate-600">
          Work with real vector stores. FAISS is available now; the others are built in the
          phases shown below.
        </p>
      </div>

      {error && (
        <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">
          {error}
        </p>
      )}

      {/* ---------- Providers ---------- */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {loading && <p className="text-sm text-slate-500">Loading providers…</p>}
        {providers.map((p) => (
          <div
            key={p.provider}
            className={`rounded-2xl p-5 ring-1 ${
              p.integrated ? "bg-white shadow-sm ring-cyan-300" : "bg-slate-50 ring-slate-200"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <h3 className="flex items-center gap-2 text-base font-semibold text-navy-900">
                <Database className="h-4 w-4 text-cyan-600" aria-hidden="true" />
                {p.label}
              </h3>
              {p.integrated ? (
                <StatusPill
                  label={p.status === "available" ? `Available${p.version ? ` v${p.version}` : ""}` : "Not installed"}
                  tone={p.status === "available" ? "ok" : "bad"}
                />
              ) : (
                <StatusPill label={`Coming soon: Phase ${p.phase}`} tone="pending" />
              )}
            </div>
            <p className="mt-1 text-xs font-medium text-slate-500">
              {p.kind}
              {p.optional ? " · optional" : ""}
            </p>
            <p className="mt-2 text-xs text-slate-600">{p.summary}</p>
          </div>
        ))}
      </div>

      {faiss && !faissReady && (
        <Card title="FAISS is not installed">
          <p className="text-sm text-slate-700">
            Run <code className="rounded bg-slate-100 px-1">pip install faiss-cpu</code> inside the
            backend virtual environment, then restart Uvicorn.
          </p>
        </Card>
      )}

      {faissReady && caps && (
        <>
          <Card title="What FAISS is (and is not)">
            <p className="text-sm text-slate-700">{caps.summary}</p>
            <ul className="mt-3 list-disc space-y-1 pl-5 text-xs text-slate-600">
              {caps.limitations.map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
            <p className="mt-3 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-600">
              Persistence: {caps.persistence}
            </p>
          </Card>

          <div className="grid gap-6 xl:grid-cols-3">
            <Card title="Create an index" className="xl:col-span-2">
              <div className="space-y-4">
                <div className="grid gap-4 md:grid-cols-2">
                  <div>
                    <label htmlFor="idx-name" className="mb-1 block text-sm font-medium text-slate-700">Name</label>
                    <input id="idx-name" value={name} onChange={(e) => setName(e.target.value)} className={inputClass} maxLength={50} />
                  </div>
                  <div>
                    <label htmlFor="idx-model" className="mb-1 block text-sm font-medium text-slate-700">Embedding model</label>
                    <select id="idx-model" value={modelId} onChange={(e) => setModelId(e.target.value)} className={inputClass}>
                      {models.map((m) => (
                        <option key={m.model_id} value={m.model_id}>{m.label}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label htmlFor="idx-metric" className="mb-1 block text-sm font-medium text-slate-700">Metric</label>
                    <select id="idx-metric" value={metric} onChange={(e) => chooseMetric(e.target.value as MetricId)} className={inputClass}>
                      <option value="cosine">Cosine (normalized inner product)</option>
                      <option value="euclidean">Euclidean (L2)</option>
                      <option value="dot">Dot product (inner product)</option>
                      <option value="manhattan">Manhattan (Flat only)</option>
                    </select>
                  </div>
                  <div>
                    <label htmlFor="idx-type" className="mb-1 block text-sm font-medium text-slate-700">Index type</label>
                    <select id="idx-type" value={indexType} onChange={(e) => chooseType(e.target.value as IndexType)} className={inputClass}>
                      {allowedTypes.map((t) => (
                        <option key={t.id} value={t.id}>{t.label}</option>
                      ))}
                    </select>
                  </div>
                </div>
                {typeInfo && <p className="rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-600">{typeInfo.summary}</p>}
                <ParamInputs
                  idPrefix="create"
                  specs={typeInfo?.params ?? []}
                  values={paramValues}
                  onChange={(key, value) => setParamValues((prev) => ({ ...prev, [key]: value }))}
                />
                <button
                  type="button"
                  onClick={handleCreate}
                  disabled={creating || !modelId}
                  className="rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60"
                >
                  {creating ? "Creating (loading the model)…" : "Create index"}
                </button>
              </div>
            </Card>

            <Card title="Your FAISS indexes">
              {indexes.length === 0 ? (
                <p className="rounded-xl border border-dashed border-slate-300 bg-slate-50 px-4 py-6 text-center text-sm text-slate-500">
                  No indexes yet. Create one to start.
                </p>
              ) : (
                <ul className="space-y-2">
                  {indexes.map((idx) => (
                    <li key={idx.name}>
                      <button
                        type="button"
                        aria-pressed={selected === idx.name}
                        onClick={() => setSelected(idx.name)}
                        className={`w-full rounded-xl p-3 text-left text-sm ring-1 ${
                          selected === idx.name
                            ? "bg-navy-900 text-white ring-navy-900"
                            : "bg-white text-slate-800 ring-slate-300 hover:bg-slate-50"
                        }`}
                      >
                        <span className="block font-semibold">{idx.name}</span>
                        <span className={`block text-xs ${selected === idx.name ? "text-cyan-200" : "text-slate-500"}`}>
                          {idx.index_type.toUpperCase()} · {idx.metric} · {idx.count} records
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </Card>
          </div>

          {selectedInfo ? (
            <IndexWorkspace
              key={selectedInfo.name}
              provider="faiss"
              info={selectedInfo}
              capabilities={caps}
              onChanged={() => refreshIndexes()}
              onDeleted={() => {
                setSelected(null);
                refreshIndexes();
              }}
            />
          ) : (
            indexes.length > 0 && (
              <p className="rounded-xl border border-dashed border-slate-300 bg-slate-50 px-4 py-6 text-center text-sm text-slate-500">
                Select an index to add records, search, and inspect it.
              </p>
            )
          )}
        </>
      )}

      <Card title="Core concepts">
        <div className="divide-y divide-slate-100">
          {databaseConcepts.map((concept) => (
            <details key={concept.title} className="py-3">
              <summary className="cursor-pointer text-sm font-semibold text-navy-900">{concept.title}</summary>
              <p className="mt-2 text-sm text-slate-600">{concept.body}</p>
            </details>
          ))}
        </div>
      </Card>
    </div>
  );
}