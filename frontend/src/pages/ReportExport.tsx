import { useEffect, useState } from "react";
import axios from "axios";
import Card from "../components/common/Card";
import { fetchRuns } from "../services/historyApi";
import { buildReport, type ReportResponse } from "../services/reportApi";
import type { RunItem } from "../types/history";
import { getErrorMessage } from "../utils/errors";

const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500";
const MAX_RUNS = 20;

export default function ReportExport() {
  const [runs, setRuns] = useState<RunItem[]>([]);
  const [picked, setPicked] = useState<Set<number>>(new Set());
  const [title, setTitle] = useState("VectorVerse experiment report");
  const [notes, setNotes] = useState("");
  const [report, setReport] = useState<ReportResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    const c = new AbortController();
    fetchRuns("", 50, 0, c.signal)
      .then((d) => setRuns(d.items))
      .catch((e) => { if (!axios.isCancel(e)) setError(getErrorMessage(e)); })
      .finally(() => { if (!c.signal.aborted) setLoading(false); });
    return () => c.abort();
  }, []);

  const toggle = (id: number) =>
    setPicked((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else if (next.size < MAX_RUNS) next.add(id);
      return next;
    });

  const handleBuild = async () => {
    setError(null); setNotice(null);
    if (picked.size === 0) { setError("Select at least one run."); return; }
    if (!title.trim()) { setError("Give the report a title."); return; }
    setBusy(true);
    try {
      const result = await buildReport({ title: title.trim(), notes, run_ids: [...picked] });
      setReport(result);
      if (result.missing_ids.length > 0) setNotice(`Runs not found and left out: ${result.missing_ids.join(", ")}.`);
    } catch (e) { setError(getErrorMessage(e)); }
    finally { setBusy(false); }
  };

  const handleCopy = async () => {
    if (!report) return;
    try {
      await navigator.clipboard.writeText(report.markdown);
      setNotice("Copied to the clipboard.");
    } catch {
      setError("The browser blocked copying. Select the text and copy it by hand, or download the file.");
    }
  };

  const handleDownload = () => {
    if (!report) return;
    const url = URL.createObjectURL(new Blob([report.markdown], { type: "text/markdown" }));
    const a = document.createElement("a");
    a.href = url; a.download = "vectorverse-report.md"; a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Report Export</h2>
        <p className="mt-1 text-slate-600">Turn selected runs into a Markdown report with parameters, results and honest caveats.</p>
      </div>

      {error && <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">{error}</p>}
      {notice && <p role="status" className="rounded-lg bg-emerald-50 px-3 py-2 text-sm text-emerald-800">{notice}</p>}

      <Card title="1. Choose runs">
        {loading ? <p className="text-sm text-slate-500">Loading…</p> : runs.length === 0 ? (
          <p className="text-sm text-slate-600">No runs yet. Run a search, benchmark or evaluation first.</p>
        ) : (
          <div className="space-y-4">
            <p className="text-xs text-slate-500">The 50 newest runs. Selected: {picked.size} of {MAX_RUNS} at most.</p>
            <ul className="max-h-72 space-y-1 overflow-y-auto">
              {runs.map((r) => (
                <li key={r.id}>
                  <label className="flex items-center gap-3 rounded px-2 py-1 text-sm hover:bg-slate-50">
                    <input type="checkbox" className="h-4 w-4" checked={picked.has(r.id)} onChange={() => toggle(r.id)} />
                    <span className="font-mono text-xs">#{r.id}</span>
                    <span className="text-xs text-slate-500">{r.module}</span>
                    <span>{r.name}</span>
                  </label>
                </li>
              ))}
            </ul>
            <div>
              <label htmlFor="r-title" className="mb-1 block text-sm font-medium text-slate-700">Title</label>
              <input id="r-title" value={title} maxLength={200} onChange={(e) => setTitle(e.target.value)} className={inputClass} />
            </div>
            <div>
              <label htmlFor="r-notes" className="mb-1 block text-sm font-medium text-slate-700">Your notes (optional): what you concluded, and what you are unsure about</label>
              <textarea id="r-notes" rows={4} value={notes} maxLength={5000} onChange={(e) => setNotes(e.target.value)} className={inputClass} />
            </div>
            <button type="button" onClick={handleBuild} disabled={busy}
              className="rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60">
              {busy ? "Building…" : "Build report"}
            </button>
          </div>
        )}
      </Card>

      {report && (
        <Card title="2. Report">
          <div className="space-y-3">
            <div className="flex flex-wrap gap-2">
              <button type="button" onClick={handleCopy} className="rounded-lg px-4 py-2 text-sm font-medium text-navy-900 ring-1 ring-slate-300 hover:bg-slate-50">Copy Markdown</button>
              <button type="button" onClick={handleDownload} className="rounded-lg px-4 py-2 text-sm font-medium text-navy-900 ring-1 ring-slate-300 hover:bg-slate-50">Download .md</button>
            </div>
            <p className="text-xs text-amber-800">The report contains your parameters, including test questions and index names. Read it before you share it.</p>
            <pre className="max-h-[32rem] overflow-auto whitespace-pre-wrap rounded-xl bg-slate-50 p-4 text-xs text-slate-800">{report.markdown}</pre>
          </div>
        </Card>
      )}
    </div>
  );
}