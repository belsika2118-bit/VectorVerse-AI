import { useEffect, useMemo, useState } from "react";
import axios from "axios";
import { Play } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import Card from "../components/common/Card";
import StatusPill from "../components/common/StatusPill";
import { indexingConcepts } from "../content/indexingConcepts";
import { fetchProviders, runFaissExperiment } from "../services/vectorStoreApi";
import type { ProviderInfo } from "../types/databases";
import type { IndexExperimentResponse } from "../types/indexing";
import { getErrorMessage } from "../utils/errors";
import { parseIntList, parseIntStrict } from "../utils/params";

type FormState = Record<string, string>;

const defaults: FormState = {
  n_vectors: "5000", dimension: "64", n_queries: "100", n_clusters: "20", k: "10",
  seed: "42", repeats: "3", hnsw_m: "16", hnsw_ef_construction: "100",
  hnsw_ef_search: "16, 32, 64, 128", ivf_nlist: "64", ivf_nprobe: "1, 2, 4, 8, 16",
};

const presets = [
  { label: "Quick (2,000 vectors)", values: { n_vectors: "2000", dimension: "64", ivf_nlist: "32" } },
  { label: "Standard (10,000)", values: { n_vectors: "10000", dimension: "64", ivf_nlist: "100" } },
  { label: "Larger (30,000, slower)", values: { n_vectors: "30000", dimension: "128", ivf_nlist: "200" } },
];

const COLORS = { flat: "#0b1f4d", hnsw: "#06b6d4", ivf: "#e11d48" } as const;
const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-sm focus:border-cyan-500";

interface ScatterPoint {
  x: number;
  y: number;
  label: string;
}

function Field(props: {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  hint?: string;
}) {
  return (
    <div>
      <label htmlFor={props.id} className="mb-1 block text-xs font-medium text-slate-700">
        {props.label}
      </label>
      <input id={props.id} value={props.value} onChange={(e) => props.onChange(e.target.value)} className={inputClass} />
      {props.hint && <p className="mt-1 text-[11px] text-slate-500">{props.hint}</p>}
    </div>
  );
}

export default function IndexingStudio() {
  const [form, setForm] = useState<FormState>(defaults);
  const [metric, setMetric] = useState<"cosine" | "euclidean" | "dot">("cosine");
  const [includeHnsw, setIncludeHnsw] = useState(true);
  const [includeIvf, setIncludeIvf] = useState(true);
  const [faiss, setFaiss] = useState<ProviderInfo | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<IndexExperimentResponse | null>(null);

  const set = (key: string) => (value: string) => setForm((prev) => ({ ...prev, [key]: value }));

  useEffect(() => {
    const controller = new AbortController();
    fetchProviders(controller.signal)
      .then((list) => setFaiss(list.find((p) => p.provider === "faiss") ?? null))
      .catch((err) => {
        if (!axios.isCancel(err)) setError(getErrorMessage(err));
      });
    return () => controller.abort();
  }, []);

  const run = async () => {
    setError(null);
    try {
      const body = {
        n_vectors: parseIntStrict(form.n_vectors, "Vectors", 100, 30000),
        dimension: parseIntStrict(form.dimension, "Dimension", 2, 256),
        n_queries: parseIntStrict(form.n_queries, "Queries", 5, 200),
        n_clusters: parseIntStrict(form.n_clusters, "Data clusters", 1, 200),
        k: parseIntStrict(form.k, "K", 1, 100),
        metric,
        seed: parseIntStrict(form.seed, "Seed", 0, 2147483647),
        repeats: parseIntStrict(form.repeats, "Repeats", 1, 5),
        include_hnsw: includeHnsw,
        hnsw_m: parseIntStrict(form.hnsw_m, "HNSW M", 4, 64),
        hnsw_ef_construction: parseIntStrict(form.hnsw_ef_construction, "efConstruction", 8, 500),
        hnsw_ef_search: parseIntList(form.hnsw_ef_search, "efSearch values", 1, 1000),
        include_ivf: includeIvf,
        ivf_nlist: parseIntStrict(form.ivf_nlist, "nlist", 1, 1024),
        ivf_nprobe: parseIntList(form.ivf_nprobe, "nprobe values", 1, 1024),
      };
      if (includeIvf && body.ivf_nlist > body.n_vectors) {
        throw new Error("nlist cannot be larger than the number of vectors.");
      }
      if (includeIvf && Math.max(...body.ivf_nprobe) > body.ivf_nlist) {
        throw new Error("nprobe values cannot be larger than nlist.");
      }
      setBusy(true);
      setOutcome(await runFaissExperiment(body));
    } catch (err) {
      setError(err instanceof Error && !axios.isAxiosError(err) ? err.message : getErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const series = useMemo(() => {
    if (!outcome) return [];
    return (["flat", "hnsw", "ivf"] as const)
      .map((family) => ({
        family,
        points: outcome.results
          .filter((r) => r.family === family)
          .map<ScatterPoint>((r) => ({ x: r.avg_latency_ms, y: r.recall_at_k, label: r.label })),
      }))
      .filter((s) => s.points.length > 0);
  }, [outcome]);

  const faissReady = faiss?.status === "available";

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Vector Indexing Studio</h2>
        <p className="mt-1 text-slate-600">
          Build exact and approximate FAISS indexes on a generated dataset and measure the
          trade-off between search speed and accuracy on your own machine.
        </p>
      </div>

      <Card title="FAISS status">
        {faiss ? (
          <div className="flex flex-wrap items-center gap-3 text-sm text-slate-700">
            <StatusPill
              label={faissReady ? `FAISS ${faiss.version ?? ""} detected` : "FAISS not installed"}
              tone={faissReady ? "ok" : "bad"}
            />
            <span>
              Index types offered here: Flat (exact), HNSW and IVF (approximate). FAISS has many
              more that VectorVerse does not use.
            </span>
          </div>
        ) : (
          <p className="text-sm text-slate-500">Checking FAISS…</p>
        )}
        {faiss && !faissReady && (
          <p className="mt-2 text-sm text-red-700">
            Run <code className="rounded bg-slate-100 px-1">pip install faiss-cpu</code> in the
            backend venv and restart Uvicorn.
          </p>
        )}
      </Card>

      <Card title="1. Configure the experiment">
        <div className="space-y-5">
          <div>
            <p className="mb-2 text-sm font-medium text-slate-700">Presets</p>
            <div className="flex flex-wrap gap-2">
              {presets.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => setForm((prev) => ({ ...prev, ...preset.values }))}
                  className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700 hover:bg-cyan-50 hover:text-cyan-700"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <fieldset className="space-y-3">
            <legend className="text-sm font-semibold text-navy-900">Dataset (generated, repeatable with the same seed)</legend>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Field id="f-n" label="Vectors (100 to 30,000)" value={form.n_vectors} onChange={set("n_vectors")} />
              <Field id="f-d" label="Dimension (2 to 256)" value={form.dimension} onChange={set("dimension")} />
              <Field id="f-q" label="Queries (5 to 200)" value={form.n_queries} onChange={set("n_queries")} />
              <Field id="f-c" label="Data clusters (1 to 200)" value={form.n_clusters} onChange={set("n_clusters")} />
              <Field id="f-k" label="K (neighbours, 1 to 100)" value={form.k} onChange={set("k")} />
              <Field id="f-seed" label="Random seed" value={form.seed} onChange={set("seed")} />
              <Field id="f-rep" label="Repeats (1 to 5)" value={form.repeats} onChange={set("repeats")} hint="Every query is timed this many times." />
              <div>
                <label htmlFor="f-metric" className="mb-1 block text-xs font-medium text-slate-700">Metric</label>
                <select
                  id="f-metric"
                  value={metric}
                  onChange={(e) => setMetric(e.target.value as typeof metric)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500"
                >
                  <option value="cosine">Cosine</option>
                  <option value="euclidean">Euclidean</option>
                  <option value="dot">Dot product</option>
                </select>
              </div>
            </div>
          </fieldset>

          <div className="grid gap-5 lg:grid-cols-2">
            <fieldset className="space-y-3 rounded-xl bg-slate-50 p-4">
              <legend className="px-1 text-sm font-semibold text-navy-900">HNSW</legend>
              <label className="flex items-center gap-2 text-sm text-slate-700">
                <input type="checkbox" checked={includeHnsw} onChange={(e) => setIncludeHnsw(e.target.checked)} className="h-4 w-4" />
                Include HNSW
              </label>
              <div className="grid gap-3 sm:grid-cols-2">
                <Field id="f-m" label="M (4 to 64)" value={form.hnsw_m} onChange={set("hnsw_m")} />
                <Field id="f-efc" label="efConstruction (8 to 500)" value={form.hnsw_ef_construction} onChange={set("hnsw_ef_construction")} />
              </div>
              <Field id="f-efs" label="efSearch values to compare" value={form.hnsw_ef_search} onChange={set("hnsw_ef_search")} hint="Up to 8 numbers. The index is built once, then searched with each value." />
            </fieldset>

            <fieldset className="space-y-3 rounded-xl bg-slate-50 p-4">
              <legend className="px-1 text-sm font-semibold text-navy-900">IVF</legend>
              <label className="flex items-center gap-2 text-sm text-slate-700">
                <input type="checkbox" checked={includeIvf} onChange={(e) => setIncludeIvf(e.target.checked)} className="h-4 w-4" />
                Include IVF
              </label>
              <Field id="f-nlist" label="nlist (clusters, 1 to 1024)" value={form.ivf_nlist} onChange={set("ivf_nlist")} hint="FAISS recommends about 39 training vectors per cluster." />
              <Field id="f-nprobe" label="nprobe values to compare" value={form.ivf_nprobe} onChange={set("ivf_nprobe")} hint="Up to 8 numbers, each at most nlist." />
            </fieldset>
          </div>

          <button
            type="button"
            onClick={run}
            disabled={busy || !faissReady}
            className="inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60"
          >
            <Play className="h-4 w-4" aria-hidden="true" />
            {busy ? "Running experiment…" : "Run experiment"}
          </button>

          {busy && (
            <p role="status" className="rounded-lg bg-cyan-50 px-3 py-2 text-sm text-cyan-800">
              Building indexes and timing every query. Larger datasets can take a minute or more.
              Please do not start another run until it finishes.
            </p>
          )}
          {error && (
            <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">{error}</p>
          )}
        </div>
      </Card>

      {outcome && (
        <Card title="2. Measured results">
          <div className="space-y-5">
            <div className="rounded-xl bg-cyan-50 p-4 text-sm text-slate-700">
              <p className="mb-1 font-semibold text-cyan-800">What this run shows</p>
              <ul className="list-disc space-y-1 pl-5">
                {outcome.insights.map((note, i) => (<li key={i}>{note}</li>))}
              </ul>
            </div>

            {outcome.warnings.length > 0 && (
              <ul role="alert" className="list-disc space-y-1 rounded-xl bg-amber-50 p-4 pl-8 text-sm text-amber-900">
                {outcome.warnings.map((w, i) => (<li key={i}>{w}</li>))}
              </ul>
            )}

            <div aria-hidden="true">
              <ResponsiveContainer width="100%" height={320}>
                <ScatterChart margin={{ top: 10, right: 24, bottom: 24, left: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis type="number" dataKey="x" name="Latency" unit=" ms"
                    label={{ value: "Average latency per query (ms), lower is faster", position: "insideBottom", offset: -12, fontSize: 12 }} />
                  <YAxis type="number" dataKey="y" name="Recall" domain={[0, 1]}
                    label={{ value: `Recall@${outcome.dataset.k}`, angle: -90, position: "insideLeft", fontSize: 12 }} />
                  <Tooltip
                    content={(props) => {
                      const point = props.payload?.[0]?.payload as ScatterPoint | undefined;
                      if (!props.active || !point) return null;
                      return (
                        <div className="rounded-lg bg-white p-2 text-xs shadow ring-1 ring-slate-200">
                          <p className="font-semibold text-navy-900">{point.label}</p>
                          <p>Latency: {point.x} ms</p>
                          <p>Recall: {point.y}</p>
                        </div>
                      );
                    }}
                  />
                  <Legend verticalAlign="top" />
                  {series.map((s) => (
                    <Scatter
                      key={s.family}
                      name={s.family === "flat" ? "Flat (exact)" : s.family.toUpperCase()}
                      data={s.points}
                      fill={COLORS[s.family]}
                      line={s.family !== "flat"}
                    />
                  ))}
                </ScatterChart>
              </ResponsiveContainer>
              <p className="text-center text-xs text-slate-500">
                Best position: top-left (high recall, low latency). Each line connects settings of one
                index family: moving along it trades speed for accuracy.
              </p>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[720px] text-left text-sm">
                <caption className="sr-only">Measured build time, latency, throughput, recall and size for each index setting</caption>
                <thead>
                  <tr className="border-b border-slate-200 text-xs text-slate-500">
                    <th scope="col" className="py-2">Setting</th>
                    <th scope="col" className="py-2">Build (ms)</th>
                    <th scope="col" className="py-2">Avg latency (ms)</th>
                    <th scope="col" className="py-2">p95 (ms)</th>
                    <th scope="col" className="py-2">QPS (1 query at a time)</th>
                    <th scope="col" className="py-2">Recall@{outcome.dataset.k}</th>
                    <th scope="col" className="py-2">Serialized size (MB)</th>
                  </tr>
                </thead>
                <tbody>
                  {outcome.results.map((r) => (
                    <tr key={r.id} className="border-b border-slate-100">
                      <th scope="row" className="py-2 font-medium text-navy-900">{r.label}</th>
                      <td className="py-2 font-mono text-xs">{r.build_ms}</td>
                      <td className="py-2 font-mono text-xs">{r.avg_latency_ms}</td>
                      <td className="py-2 font-mono text-xs">{r.p95_latency_ms}</td>
                      <td className="py-2 font-mono text-xs">{r.qps}</td>
                      <td className="py-2 font-mono text-xs font-bold text-navy-900">{r.recall_at_k.toFixed(3)}</td>
                      <td className="py-2 font-mono text-xs">{r.serialized_mb}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="rounded-xl bg-slate-50 p-4 text-xs text-slate-600">
              <p className="mb-1 font-semibold text-navy-900">How to read this honestly</p>
              <ul className="list-disc space-y-1 pl-5">
                <li>Recall is measured against Flat (exact) search on the same data and metric, so Flat is 1.000 by definition.</li>
                <li>Build time for HNSW and IVF is shared by all of that family's rows. IVF includes training. HNSW build uses several CPU threads.</li>
                <li>Results depend on your hardware, the dataset and the parameters. Treat them as an experiment on this machine, not a universal ranking.</li>
              </ul>
              <p className="mt-2 font-mono text-[11px]">
                Dataset: {Object.entries(outcome.dataset).map(([key, v]) => `${key}=${v}`).join(", ")}
              </p>
              <p className="mt-1 font-mono text-[11px]">
                Hardware: {Object.entries(outcome.hardware).map(([key, v]) => `${key}=${String(v)}`).join(", ")}
              </p>
              <p className="mt-1">Total experiment time: {(outcome.total_ms / 1000).toFixed(1)} s.</p>
            </div>
          </div>
        </Card>
      )}

      <Card title="Core concepts">
        <div className="divide-y divide-slate-100">
          {indexingConcepts.map((concept) => (
            <details key={concept.title} className="py-3">
              <summary className="cursor-pointer text-sm font-semibold text-navy-900">{concept.title}</summary>
              <p className="mt-2 text-sm text-slate-600">{concept.body}</p>
              {concept.example && (
                <p className="mt-2 rounded-lg bg-slate-50 px-3 py-2 font-mono text-xs text-slate-700">{concept.example}</p>
              )}
            </details>
          ))}
        </div>
      </Card>
    </div>
  );
}