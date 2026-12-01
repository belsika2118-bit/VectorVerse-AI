import { useEffect, useMemo, useState } from "react";
import axios from "axios";
import { Play } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import Card from "../components/common/Card";
import { similarityConcepts } from "../content/similarityConcepts";
import {
  fetchEmbeddingModels,
  fetchSimilarityMetrics,
  runNumericSimilarity,
  runSimilaritySearch,
} from "../services/api";
import type { ModelInfo } from "../types/embeddings";
import type {
  MetricId,
  MetricInfo,
  NumericSimilarityResponse,
  SimilaritySearchResponse,
} from "../types/similarity";
import { getErrorMessage } from "../utils/errors";
import { parseVector } from "../utils/vectors";

const MAX_CANDIDATES = 9;
const MAX_CHARS = 1000;

type Mode = "sentences" | "numbers";

const sentenceExamples = [
  {
    label: "Cats vs finance",
    query: "A cat is sleeping on the sofa",
    candidates:
      "A kitten naps on the couch\nThe dog barks at the mailman\nStock prices dropped sharply today",
  },
  {
    label: "Support question",
    query: "How do I reset my password?",
    candidates:
      "I forgot my login credentials\nWhere can I change my email address?\nWhat time does the store open?",
  },
  {
    label: "Keyword trap",
    query: "Apple released a new phone",
    candidates:
      "The new iPhone was announced by Apple\nI ate an apple pie yesterday\nSmartphone makers unveil new devices",
  },
];

const numberExamples = [
  { label: "Same direction, 2x length", a: "1, 2", b: "2, 4" },
  { label: "Perpendicular", a: "1, 0", b: "0, 1" },
  { label: "Opposite", a: "1, 2", b: "-1, -2" },
  { label: "Same direction, 10x length", a: "1, 1", b: "10, 10" },
];

const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500";

const METRIC_ORDER: MetricId[] = ["cosine", "dot", "euclidean", "manhattan"];

function fmt(x: number | null): string {
  return x === null ? "undefined" : Number(x.toPrecision(5)).toString();
}

function directionText(metric: MetricInfo): string {
  return metric.higher_is_better
    ? "Higher score = more similar"
    : "Lower score = closer (more similar)";
}

function KindBadge({ metric }: { metric: MetricInfo }) {
  return (
    <span
      className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
        metric.kind === "similarity" ? "bg-cyan-50 text-cyan-800" : "bg-amber-50 text-amber-800"
      }`}
    >
      {metric.kind === "similarity" ? "Similarity ↑" : "Distance ↓"}
    </span>
  );
}

export default function SimilarityPlayground() {
  const [metrics, setMetrics] = useState<MetricInfo[]>([]);
  const [metricId, setMetricId] = useState<MetricId>("cosine");
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelId, setModelId] = useState("");

  const [mode, setMode] = useState<Mode>("sentences");
  const [query, setQuery] = useState(sentenceExamples[0].query);
  const [candidatesText, setCandidatesText] = useState(sentenceExamples[0].candidates);
  const [normalize, setNormalize] = useState(false);
  const [aText, setAText] = useState(numberExamples[0].a);
  const [bText, setBText] = useState(numberExamples[0].b);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [searchResult, setSearchResult] = useState<SimilaritySearchResponse | null>(null);
  const [numericResult, setNumericResult] = useState<NumericSimilarityResponse | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const [metricData, modelData] = await Promise.all([
          fetchSimilarityMetrics(controller.signal),
          fetchEmbeddingModels(controller.signal),
        ]);
        setMetrics(metricData.metrics);
        setModels(modelData.models);
        setModelId(modelData.default_model_id);
      } catch (err) {
        if (axios.isCancel(err)) return;
        setError(getErrorMessage(err));
      }
    }
    load();
    return () => controller.abort();
  }, []);

  const metricById = useMemo(
    () => new Map(metrics.map((m) => [m.id, m] as const)),
    [metrics]
  );
  const orderedMetrics = METRIC_ORDER.map((id) => metricById.get(id)).filter(
    (m): m is MetricInfo => m !== undefined
  );
  const currentMetric = metricById.get(metricId);
  const selectedModel = models.find((m) => m.model_id === modelId);

  const candidates = useMemo(
    () => candidatesText.split("\n").map((l) => l.trim()).filter(Boolean),
    [candidatesText]
  );
  const aParsed = useMemo(() => parseVector(aText), [aText]);
  const bParsed = useMemo(() => parseVector(bText), [bText]);

  // The response contains every metric's score and rank, so switching metric
  // re-sorts instantly without another request.
  const ranked = useMemo(() => {
    if (!searchResult) return [];
    return [...searchResult.results].sort(
      (x, y) => (x.ranks[metricId] ?? 1e9) - (y.ranks[metricId] ?? 1e9)
    );
  }, [searchResult, metricId]);

  const chartData = ranked.map((r) => ({
    name: `C${r.index + 1}`,
    score: r.scores[metricId] ?? 0,
  }));

  const runSentences = async () => {
    if (!query.trim()) return setError("Enter a query sentence.");
    if (candidates.length === 0) return setError("Enter at least one candidate sentence.");
    if (candidates.length > MAX_CANDIDATES) {
      return setError(`Use at most ${MAX_CANDIDATES} candidate sentences.`);
    }
    if (query.length > MAX_CHARS || candidates.some((c) => c.length > MAX_CHARS)) {
      return setError(`Each sentence can have at most ${MAX_CHARS} characters.`);
    }
    setBusy(true);
    try {
      setSearchResult(
        await runSimilaritySearch({ query: query.trim(), candidates, metric: metricId, modelId, normalize })
      );
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const runNumbers = async () => {
    if (aParsed.error) return setError(`Vector A: ${aParsed.error}`);
    if (bParsed.error) return setError(`Vector B: ${bParsed.error}`);
    if (aParsed.values.length !== bParsed.values.length) {
      return setError(
        `Both vectors need the same number of dimensions (A has ${aParsed.values.length}, B has ${bParsed.values.length}).`
      );
    }
    setBusy(true);
    try {
      setNumericResult(await runNumericSimilarity(aParsed.values, bParsed.values));
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const handleRun = async () => {
    setError(null);
    if (mode === "sentences") await runSentences();
    else await runNumbers();
  };

  const busyMessage =
    busy && mode === "sentences" && selectedModel && !selectedModel.loaded
      ? `Loading ${selectedModel.label}. The first use may download about ${selectedModel.approx_size_mb} MB…`
      : busy
        ? "Working…"
        : null;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Similarity Search Playground</h2>
        <p className="mt-1 text-slate-600">
          Compare how four metrics score and rank the same data. Pick a metric, run an
          experiment, then switch metrics to see how the ranking changes.
        </p>
      </div>

      {/* ---------- Metric selector ---------- */}
      <Card title="1. Choose a metric">
        {orderedMetrics.length === 0 ? (
          <p className="text-sm text-slate-500">Loading metrics…</p>
        ) : (
          <>
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4" role="group" aria-label="Metric">
              {orderedMetrics.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  aria-pressed={metricId === m.id}
                  onClick={() => setMetricId(m.id)}
                  className={`rounded-xl p-4 text-left ring-1 transition-colors ${
                    metricId === m.id
                      ? "bg-navy-900 text-white ring-navy-900"
                      : "bg-white text-slate-800 ring-slate-300 hover:bg-slate-50"
                  }`}
                >
                  <span className="block text-sm font-semibold">{m.label}</span>
                  <span
                    className={`mt-1 block text-xs ${
                      metricId === m.id ? "text-cyan-200" : "text-slate-500"
                    }`}
                  >
                    {m.kind === "similarity" ? "Similarity: higher is closer" : "Distance: lower is closer"}
                  </span>
                </button>
              ))}
            </div>

            {currentMetric && (
              <div className="mt-4 rounded-xl bg-slate-50 p-4 text-sm text-slate-700">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-navy-900">{currentMetric.label}</span>
                  <KindBadge metric={currentMetric} />
                  <span className="text-xs text-slate-500">Range: {currentMetric.value_range}</span>
                </div>
                <p className="mt-2 font-mono text-xs text-navy-900">{currentMetric.formula}</p>
                <p className="mt-2">{currentMetric.explanation}</p>
                <p className="mt-2 text-xs text-slate-500">{currentMetric.caveat}</p>
              </div>
            )}
          </>
        )}
      </Card>

      {/* ---------- Experiment ---------- */}
      <Card title="2. Run an experiment">
        <div className="space-y-4">
          <div className="flex gap-2" role="group" aria-label="Experiment type">
            {(["sentences", "numbers"] as Mode[]).map((m) => (
              <button
                key={m}
                type="button"
                aria-pressed={mode === m}
                onClick={() => {
                  setMode(m);
                  setError(null);
                }}
                className={`rounded-lg px-3 py-1.5 text-sm font-medium ring-1 ${
                  mode === m
                    ? "bg-cyan-500 text-navy-900 ring-cyan-500"
                    : "bg-white text-slate-700 ring-slate-300 hover:bg-slate-50"
                }`}
              >
                {m === "sentences" ? "Sentences (real embeddings)" : "Numbers (small vectors)"}
              </button>
            ))}
          </div>

          {mode === "sentences" ? (
            <>
              <div className="flex flex-wrap gap-2">
                {sentenceExamples.map((ex) => (
                  <button
                    key={ex.label}
                    type="button"
                    onClick={() => {
                      setQuery(ex.query);
                      setCandidatesText(ex.candidates);
                    }}
                    className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700 hover:bg-cyan-50 hover:text-cyan-700"
                  >
                    {ex.label}
                  </button>
                ))}
              </div>

              <div className="grid gap-4 md:grid-cols-2">
                <div>
                  <label htmlFor="sim-model" className="mb-1 block text-sm font-medium text-slate-700">
                    Embedding model
                  </label>
                  <select
                    id="sim-model"
                    value={modelId}
                    onChange={(e) => setModelId(e.target.value)}
                    className={inputClass}
                  >
                    {models.map((m) => (
                      <option key={m.model_id} value={m.model_id}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </div>
                <label className="flex items-center gap-2 self-end rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-700">
                  <input
                    type="checkbox"
                    checked={normalize}
                    onChange={(e) => setNormalize(e.target.checked)}
                    className="h-4 w-4"
                  />
                  L2-normalize vectors before comparing
                </label>
              </div>

              <div>
                <label htmlFor="sim-query" className="mb-1 block text-sm font-medium text-slate-700">
                  Query sentence
                </label>
                <input
                  id="sim-query"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  className={inputClass}
                />
              </div>

              <div>
                <label htmlFor="sim-candidates" className="mb-1 block text-sm font-medium text-slate-700">
                  Candidate sentences (one per line, up to {MAX_CANDIDATES})
                </label>
                <textarea
                  id="sim-candidates"
                  rows={5}
                  value={candidatesText}
                  onChange={(e) => setCandidatesText(e.target.value)}
                  className={inputClass}
                />
                <p className="mt-1 text-xs text-slate-500">
                  {candidates.length} candidate{candidates.length === 1 ? "" : "s"}
                </p>
              </div>
            </>
          ) : (
            <>
              <div className="flex flex-wrap gap-2">
                {numberExamples.map((ex) => (
                  <button
                    key={ex.label}
                    type="button"
                    onClick={() => {
                      setAText(ex.a);
                      setBText(ex.b);
                    }}
                    className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700 hover:bg-cyan-50 hover:text-cyan-700"
                  >
                    {ex.label}
                  </button>
                ))}
              </div>
              <div className="grid gap-4 md:grid-cols-2">
                <div>
                  <label htmlFor="sim-a" className="mb-1 block text-sm font-medium text-slate-700">
                    Vector A
                  </label>
                  <input
                    id="sim-a"
                    value={aText}
                    onChange={(e) => setAText(e.target.value)}
                    className={`${inputClass} font-mono`}
                  />
                  <p className="mt-1 text-xs text-slate-500">
                    {aParsed.error ? aParsed.error : `${aParsed.values.length} dimensions`}
                  </p>
                </div>
                <div>
                  <label htmlFor="sim-b" className="mb-1 block text-sm font-medium text-slate-700">
                    Vector B
                  </label>
                  <input
                    id="sim-b"
                    value={bText}
                    onChange={(e) => setBText(e.target.value)}
                    className={`${inputClass} font-mono`}
                  />
                  <p className="mt-1 text-xs text-slate-500">
                    {bParsed.error ? bParsed.error : `${bParsed.values.length} dimensions`}
                  </p>
                </div>
              </div>
            </>
          )}

          <button
            type="button"
            onClick={handleRun}
            disabled={busy || (mode === "sentences" && !modelId)}
            className="inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60"
          >
            <Play className="h-4 w-4" aria-hidden="true" />
            {busy ? "Calculating…" : mode === "sentences" ? "Rank sentences" : "Calculate all metrics"}
          </button>

          {busyMessage && (
            <p role="status" className="rounded-lg bg-cyan-50 px-3 py-2 text-sm text-cyan-800">
              {busyMessage}
            </p>
          )}
          {error && (
            <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">
              {error}
            </p>
          )}
        </div>
      </Card>

      {/* ---------- Sentence results ---------- */}
      {mode === "sentences" && searchResult && currentMetric && (
        <Card title="3. Results">
          <div className="space-y-5">
            <div className="rounded-xl bg-navy-50 p-4 text-sm text-slate-700">
              <p>
                Ranked by <strong>{currentMetric.label}</strong> ({directionText(currentMetric)}).
                Model <span className="font-mono text-xs">{searchResult.model_id}</span>,{" "}
                <strong>{searchResult.dimension}</strong> dimensions, encoded in{" "}
                <strong>{searchResult.encode_ms} ms</strong>.
              </p>
              <p className="mt-2 text-xs text-slate-600">
                Query: <strong>{searchResult.query}</strong>
              </p>
            </div>

            <div aria-hidden="true">
              <ResponsiveContainer width="100%" height={Math.max(180, chartData.length * 48)}>
                <BarChart data={chartData} layout="vertical" margin={{ left: 10, right: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" domain={metricId === "cosine" ? [-1, 1] : undefined} />
                  <YAxis type="category" dataKey="name" width={40} />
                  <Tooltip formatter={(value) => fmt(Number(value))} />
                  <Bar dataKey="score" name={currentMetric.label} radius={[0, 6, 6, 0]}>
                    {chartData.map((_, i) => (
                      <Cell key={i} fill={i === 0 ? "#06b6d4" : "#0b1f4d"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <p className="text-center text-xs text-slate-500">
                {currentMetric.label}: top bar is the best match
                {currentMetric.higher_is_better ? " (highest score)" : " (lowest distance)"}
              </p>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px] text-left text-sm">
                <caption className="sr-only">
                  Every candidate scored with every metric, ordered by {currentMetric.label}
                </caption>
                <thead>
                  <tr className="border-b border-slate-200 text-xs text-slate-500">
                    <th scope="col" className="py-2 pr-3">Candidate</th>
                    {orderedMetrics.map((m) => (
                      <th
                        key={m.id}
                        scope="col"
                        className={`px-3 py-2 ${m.id === metricId ? "bg-cyan-50 text-cyan-800" : ""}`}
                      >
                        {m.label} {m.higher_is_better ? "↑" : "↓"}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {ranked.map((r) => (
                    <tr key={r.index} className="border-b border-slate-100 align-top">
                      <th scope="row" className="py-2 pr-3 font-normal text-slate-800">
                        <span className="font-semibold text-navy-900">C{r.index + 1}</span> {r.text}
                      </th>
                      {orderedMetrics.map((m) => (
                        <td
                          key={m.id}
                          className={`px-3 py-2 font-mono text-xs ${
                            m.id === metricId ? "bg-cyan-50 font-bold text-navy-900" : "text-slate-700"
                          }`}
                        >
                          {fmt(r.scores[m.id])}
                          <span className="ml-1 text-[10px] font-sans text-slate-500">
                            #{r.ranks[m.id] ?? "–"}
                          </span>
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="rounded-xl bg-cyan-50 p-4 text-sm text-slate-700">
              <p className="mb-1 font-semibold text-cyan-800">What this experiment shows</p>
              <ul className="list-disc space-y-1 pl-5">
                {searchResult.notes.map((note, i) => (
                  <li key={i}>{note}</li>
                ))}
              </ul>
              <p className="mt-2 text-xs text-slate-600">
                Click another metric above to re-rank these same results instantly. The arrows
                show whether a higher (↑) or lower (↓) value is better. Scores are only
                comparable within the same metric and model.
              </p>
            </div>
          </div>
        </Card>
      )}

      {/* ---------- Numeric results ---------- */}
      {mode === "numbers" && numericResult && (
        <Card title="3. Results">
          <div className="space-y-4">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <caption className="sr-only">All four metrics for vectors A and B</caption>
                <thead>
                  <tr className="border-b border-slate-200 text-xs text-slate-500">
                    <th scope="col" className="py-2">Metric</th>
                    <th scope="col" className="py-2">Type</th>
                    <th scope="col" className="py-2">Score</th>
                    <th scope="col" className="py-2">Better is</th>
                  </tr>
                </thead>
                <tbody>
                  {orderedMetrics.map((m) => (
                    <tr
                      key={m.id}
                      className={`border-b border-slate-100 ${m.id === metricId ? "bg-cyan-50" : ""}`}
                    >
                      <th scope="row" className="py-2 font-medium text-navy-900">{m.label}</th>
                      <td className="py-2"><KindBadge metric={m} /></td>
                      <td className="py-2 font-mono font-bold text-navy-900">
                        {fmt(numericResult.scores[m.id])}
                      </td>
                      <td className="py-2 text-xs text-slate-600">
                        {m.higher_is_better ? "higher" : "lower"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="divide-y divide-slate-100 rounded-xl ring-1 ring-slate-200">
              {orderedMetrics.map((m) => (
                <details key={m.id} className="px-4 py-3" open={m.id === metricId}>
                  <summary className="cursor-pointer text-sm font-semibold text-navy-900">
                    {m.label}: calculation steps
                  </summary>
                  <ol className="mt-2 list-decimal space-y-1 pl-5">
                    {(numericResult.steps[m.id] ?? []).map((step, i) => (
                      <li key={i} className="break-words font-mono text-xs leading-relaxed text-slate-700">
                        {step}
                      </li>
                    ))}
                  </ol>
                </details>
              ))}
            </div>

            {numericResult.notes.length > 0 && (
              <div className="rounded-xl bg-cyan-50 p-4 text-sm text-slate-700">
                <p className="mb-1 font-semibold text-cyan-800">What this shows</p>
                <ul className="list-disc space-y-1 pl-5">
                  {numericResult.notes.map((n, i) => (
                    <li key={i}>{n}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </Card>
      )}

      <Card title="Core concepts">
        <div className="divide-y divide-slate-100">
          {similarityConcepts.map((concept) => (
            <details key={concept.title} className="py-3">
              <summary className="cursor-pointer text-sm font-semibold text-navy-900">
                {concept.title}
              </summary>
              <p className="mt-2 text-sm text-slate-600">{concept.body}</p>
              {concept.example && (
                <p className="mt-2 rounded-lg bg-slate-50 px-3 py-2 font-mono text-xs text-slate-700">
                  {concept.example}
                </p>
              )}
            </details>
          ))}
        </div>
      </Card>
    </div>
  );
}   