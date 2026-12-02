import { useEffect, useMemo, useState } from "react";
import axios from "axios";
import Card from "../components/common/Card";
import { compareRuns, deleteOlderThan, deleteRun, fetchModules, fetchRuns } from "../services/historyApi";
import type { CompareResponse, DiffRow, ModulesResponse, RunItem } from "../types/history";
import { getErrorMessage } from "../utils/errors";
import { parseIntStrict } from "../utils/params";

const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500";
const PAGE = 25;
const show = (v: unknown) => (v === null || v === undefined ? "–" : typeof v === "object" ? JSON.stringify(v) : String(v));
const when = (iso: string | null) => (iso ? new Date(iso).toLocaleString() : "not recorded");

function DiffTable({ title, rows }: { title: string; rows: DiffRow[] }) {
  return (
    <div>
      <p className="mb-1 text-sm font-semibold text-navy-900">{title}</p>
      {rows.length === 0 ? (
        <p className="text-xs text-slate-500">No differences.</p>
      ) : (
        <table className="w-full text-left text-xs">
          <thead><tr className="border-b border-slate-200 text-slate-500"><th className="py-1">Key</th><th>Run A</th><th>Run B</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key} className="border-b border-slate-100">
                <th scope="row" className="py-1 pr-3 font-mono font-medium">{r.key}</th>
                <td className="pr-3 font-mono">{show(r.a)}</td>
                <td className="font-mono">{show(r.b)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

/** One metric over time (oldest left). Few points are an anecdote, so the count is shown. */
function Trend({ runs, metric }: { runs: RunItem[]; metric: string }) {
  const points = runs.filter((r) => metric in r.metrics).slice().reverse();
  if (points.length < 2) return <p className="text-xs text-slate-500">Need at least 2 runs with this metric.</p>;
  const values = points.map((p) => p.metrics[metric]);
  const min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
  const x = (i: number) => 30 + (i / (points.length - 1)) * 540;
  const y = (v: number) => 110 - ((v - min) / span) * 90;
  return (
    <figure>
      <svg viewBox="0 0 600 140" role="img" className="w-full"
        aria-label={`${metric} over ${points.length} runs, from ${min} to ${max}`}>
        <polyline fill="none" stroke="#06b6d4" strokeWidth="2" points={points.map((p, i) => `${x(i)},${y(p.metrics[metric])}`).join(" ")} />
        {points.map((p, i) => (
          <circle key={p.id} cx={x(i)} cy={y(p.metrics[metric])} r="4" fill="#0891b2">
            <title>{`run #${p.id}: ${p.metrics[metric]}`}</title>
          </circle>
        ))}
        <text x="4" y="24" fontSize="10" fill="#64748b">{max}</text>
        <text x="4" y="112" fontSize="10" fill="#64748b">{min}</text>
        <text x="30" y="134" fontSize="10" fill="#64748b">oldest</text>
        <text x="570" y="134" fontSize="10" textAnchor="end" fill="#64748b">newest</text>
      </svg>
      <figcaption className="text-[11px] text-slate-500">
        {points.length} runs. Runs may differ in data, model or machine load: check the diff before drawing conclusions.
      </figcaption>
    </figure>
  );
}

export default function ExperimentHistory() {
  const [mods, setMods] = useState<ModulesResponse | null>(null);
  const [module, setModule] = useState("");
  const [offset, setOffset] = useState(0);
  const [runs, setRuns] = useState<RunItem[]>([]);
  const [total, setTotal] = useState(0);
  const [picked, setPicked] = useState<number[]>([]);
  const [compare, setCompare] = useState<CompareResponse | null>(null);
  const [metric, setMetric] = useState("");
  const [days, setDays] = useState("90");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    const c = new AbortController();
    fetchModules(c.signal).then(setMods).catch((e) => { if (!axios.isCancel(e)) setError(getErrorMessage(e)); });
    return () => c.abort();
  }, [reload]);

  useEffect(() => {
    const c = new AbortController();
    setLoading(true);
    fetchRuns(module, PAGE, offset, c.signal)
      .then((d) => { setRuns(d.items); setTotal(d.total); })
      .catch((e) => { if (!axios.isCancel(e)) setError(getErrorMessage(e)); })
      .finally(() => { if (!c.signal.aborted) setLoading(false); });
    return () => c.abort();
  }, [module, offset, reload]);

  const metricNames = useMemo(() => [...new Set(runs.flatMap((r) => Object.keys(r.metrics)))].sort(), [runs]);
  useEffect(() => { if (!metricNames.includes(metric)) setMetric(metricNames[0] ?? ""); }, [metricNames, metric]);

  const togglePick = (id: number) =>
    setPicked((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : prev.length >= 2 ? [prev[1], id] : [...prev, id]));

  const handleCompare = async () => {
    setError(null);
    try {
      const [a, b] = [...picked].sort((x, y) => x - y); // A is the older run
      setCompare(await compareRuns(a, b));
    } catch (e) { setError(getErrorMessage(e)); }
  };

  const handleDelete = async (id: number) => {
    if (!window.confirm(`Delete run #${id}? This cannot be undone.`)) return;
    setError(null);
    try {
      await deleteRun(id);
      setPicked((p) => p.filter((x) => x !== id));
      setCompare(null);
      setReload((n) => n + 1);
    } catch (e) { setError(getErrorMessage(e)); }
  };

  const handleDeleteOld = async () => {
    setError(null); setNotice(null);
    try {
      const n = parseIntStrict(days, "Days", 1, 3650);
      if (!window.confirm(`Delete ALL runs older than ${n} days, in every module? This cannot be undone.`)) return;
      const removed = await deleteOlderThan(n);
      setNotice(`Deleted ${removed} run${removed === 1 ? "" : "s"}.`);
      setOffset(0); setCompare(null); setReload((x) => x + 1);
    } catch (e) { setError(e instanceof Error && !axios.isAxiosError(e) ? e.message : getErrorMessage(e)); }
  };

  const exportCsv = () => {
    const esc = (v: unknown) => `"${show(v).replace(/"/g, '""')}"`;
    const lines = [["id", "module", "name", "created_at", "duration_ms", "parameters", "result"].join(",")];
    for (const r of runs) lines.push([r.id, r.module, r.name, r.created_at ?? "", r.duration_ms ?? "", esc(r.parameters), esc(r.result)].map((v) => (typeof v === "string" ? v : String(v))).join(","));
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
    const a = document.createElement("a");
    a.href = url; a.download = "vectorverse-history.csv"; a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Experiment History</h2>
        <p className="mt-1 text-slate-600">Every search, benchmark, RAG and evaluation run is logged. Filter them, compare two runs and watch a metric over time.</p>
      </div>

      {error && <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">{error}</p>}
      {notice && <p role="status" className="rounded-lg bg-emerald-50 px-3 py-2 text-sm text-emerald-800">{notice}</p>}
      {mods && (!mods.capabilities.has_parameters || !mods.capabilities.has_result || !mods.capabilities.has_time) && (
        <p className="rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-900">
          The experiments table lacks: {[!mods.capabilities.has_parameters && "parameters", !mods.capabilities.has_result && "result", !mods.capabilities.has_time && "a time column"].filter(Boolean).join(", ")}.
          Those parts show "not recorded" or are disabled.
        </p>
      )}

      <Card title="1. Runs">
        <div className="space-y-4">
          <div className="flex flex-wrap items-end gap-3">
            <div className="w-56">
              <label htmlFor="h-module" className="mb-1 block text-sm font-medium text-slate-700">Module</label>
              <select id="h-module" value={module} onChange={(e) => { setModule(e.target.value); setOffset(0); setPicked([]); setCompare(null); }} className={inputClass}>
                <option value="">all modules</option>
                {mods?.modules.map((m) => (<option key={m.module} value={m.module}>{m.module} ({m.count})</option>))}
              </select>
            </div>
            <button type="button" onClick={handleCompare} disabled={picked.length !== 2}
              className="rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-50">
              Compare selected ({picked.length}/2)
            </button>
            <button type="button" onClick={exportCsv} disabled={runs.length === 0}
              className="rounded-lg px-4 py-2 text-sm font-medium text-navy-900 ring-1 ring-slate-300 hover:bg-slate-50 disabled:opacity-50">
              Download this page as CSV
            </button>
          </div>

          {loading ? <p className="text-sm text-slate-500">Loading…</p> : runs.length === 0 ? (
            <p className="rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-600">No runs yet. Use Advanced Search, Benchmark, Ask or Evaluation, then come back.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[720px] text-left text-sm">
                <caption className="sr-only">Logged experiment runs, newest first</caption>
                <thead>
                  <tr className="border-b border-slate-200 text-xs text-slate-500">
                    <th scope="col" className="py-2">Pick</th><th scope="col">#</th><th scope="col">Module</th>
                    <th scope="col">Name</th><th scope="col">When</th><th scope="col">Duration</th><th scope="col"><span className="sr-only">Delete</span></th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((r) => (
                    <tr key={r.id} className="border-b border-slate-100 align-top">
                      <td className="py-2"><input type="checkbox" className="h-4 w-4" aria-label={`Select run ${r.id}`} checked={picked.includes(r.id)} onChange={() => togglePick(r.id)} /></td>
                      <td className="font-mono text-xs">{r.id}</td>
                      <td className="text-xs">{r.module}</td>
                      <td className="text-xs">{r.name}</td>
                      <td className="text-xs text-slate-600">{when(r.created_at)}</td>
                      <td className="font-mono text-xs">{r.duration_ms === null ? "–" : `${Math.round(r.duration_ms)} ms`}</td>
                      <td><button type="button" onClick={() => handleDelete(r.id)} className="text-xs text-red-700 underline">delete</button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="flex items-center justify-between text-xs text-slate-600">
            <span>{total === 0 ? "0 runs" : `${offset + 1} to ${Math.min(offset + PAGE, total)} of ${total}`}</span>
            <span className="flex gap-2">
              <button type="button" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))} className="rounded px-3 py-1 ring-1 ring-slate-300 disabled:opacity-50">Newer</button>
              <button type="button" disabled={offset + PAGE >= total} onClick={() => setOffset(offset + PAGE)} className="rounded px-3 py-1 ring-1 ring-slate-300 disabled:opacity-50">Older</button>
            </span>
          </div>
        </div>
      </Card>

      {compare && (
        <Card title={`2. Run #${compare.a.id} (A) against run #${compare.b.id} (B)`}>
          <div className="space-y-4">
            {!compare.same_module && <p role="alert" className="rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-900">These runs come from different modules, so most keys will differ.</p>}
            <DiffTable title="Parameters that differ" rows={compare.parameter_diff} />
            <DiffTable title="Results that differ" rows={compare.result_diff} />
            <p className="text-xs text-slate-500">If several parameters changed at once, you cannot say which one caused the result change. Change one thing at a time.</p>
          </div>
        </Card>
      )}

      <Card title="3. Trend">
        {metricNames.length === 0 ? (
          <p className="text-sm text-slate-600">No numeric results on this page yet.</p>
        ) : (
          <div className="space-y-3">
            <div className="max-w-sm">
              <label htmlFor="h-metric" className="mb-1 block text-sm font-medium text-slate-700">Metric (from the runs on this page)</label>
              <select id="h-metric" value={metric} onChange={(e) => setMetric(e.target.value)} className={`${inputClass} font-mono`}>
                {metricNames.map((m) => (<option key={m} value={m}>{m}</option>))}
              </select>
            </div>
            <Trend runs={runs} metric={metric} />
          </div>
        )}
      </Card>

      <Card title="Clean up">
        <div className="flex flex-wrap items-end gap-3">
          <div className="w-40">
            <label htmlFor="h-days" className="mb-1 block text-sm font-medium text-slate-700">Older than (days)</label>
            <input id="h-days" inputMode="numeric" value={days} onChange={(e) => setDays(e.target.value)} className={`${inputClass} font-mono`} />
          </div>
          <button type="button" onClick={handleDeleteOld} disabled={mods?.capabilities.has_time === false}
            className="rounded-lg px-4 py-2 text-sm font-medium text-red-700 ring-1 ring-red-300 hover:bg-red-50 disabled:opacity-50">
            Delete old runs
          </button>
        </div>
      </Card>
    </div>
  );
}