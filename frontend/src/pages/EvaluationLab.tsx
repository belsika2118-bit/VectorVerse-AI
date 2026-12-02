import { useEffect, useState } from "react";
import axios from "axios";
import { Link } from "react-router";
import { ClipboardCheck } from "lucide-react";
import Card from "../components/common/Card";
import { listTargets } from "../services/documentApi";
import { runEvaluation } from "../services/evaluationApi";
import { fetchProviders } from "../services/vectorStoreApi";
import type { SearchMode, SearchTarget } from "../types/documents";
import type { CaseResult, EvalBody, EvalCase, EvalResponse } from "../types/evaluation";
import { getErrorMessage } from "../utils/errors";
import { parseIntStrict } from "../utils/params";

const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500";
const friendly = (err: unknown) =>
  err instanceof Error && !axios.isAxiosError(err) ? err.message : getErrorMessage(err);
const keyOf = (t: SearchTarget) => `${t.provider}/${t.index_name}`;
const ALL_MODES: SearchMode[] = ["vector", "keyword", "hybrid"];
const pct = (x: number | null) => (x === null ? "n/a" : `${Math.round(x * 100)}%`);

/** One line per question: question | expected document title | expected text snippet */
function parseCases(text: string): EvalCase[] {
  const cases: EvalCase[] = [];
  text.split("\n").forEach((raw, index) => {
    const line = raw.trim();
    if (!line || line.startsWith("#")) return;
    const parts = line.split("|").map((s) => s.trim());
    if (parts.length > 3) throw new Error(`Line ${index + 1}: use "|" at most twice (question | title | snippet).`);
    if (!parts[0]) throw new Error(`Line ${index + 1}: the question is empty.`);
    cases.push({ question: parts[0], expected_title: parts[1] || null, expected_contains: parts[2] || null });
  });
  if (cases.length === 0) throw new Error("Add at least one test question.");
  if (cases.length > 50) throw new Error("At most 50 questions per run.");
  return cases;
}

function cellFor(c: CaseResult, mode: string): { text: string; good: boolean } {
  const r = c.results[mode];
  if (!r) return { text: "–", good: true };
  if (c.answerable) {
    return r.first_relevant_rank !== null
      ? { text: `found at #${r.first_relevant_rank}`, good: true }
      : { text: `MISS (top: ${r.top_title ?? "nothing"})`, good: false };
  }
  return r.returned === 0
    ? { text: "abstained", good: true }
    : { text: `answered with ${r.returned} result${r.returned === 1 ? "" : "s"}`, good: false };
}

export default function EvaluationLab() {
  const [targets, setTargets] = useState<SearchTarget[]>([]);
  const [selected, setSelected] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [modes, setModes] = useState<Set<SearchMode>>(new Set(ALL_MODES));
  const [k, setK] = useState("5");
  const [alpha, setAlpha] = useState(0.5);
  const [thresholdText, setThresholdText] = useState("");
  const [language, setLanguage] = useState<"english" | "simple">("english");
  const [rerank, setRerank] = useState(false);
  const [casesText, setCasesText] = useState("");

  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<EvalResponse | null>(null);
  const [onlyProblems, setOnlyProblems] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([listTargets(controller.signal), fetchProviders(controller.signal)])
      .then(([targetList, providerList]) => {
        const usable = new Set(providerList.filter((p) => p.integrated && p.status === "available").map((p) => p.provider));
        const available = targetList.filter((t) => usable.has(t.provider));
        setTargets(available);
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

  const toggleMode = (m: SearchMode) =>
    setModes((prev) => {
      const next = new Set(prev);
      if (next.has(m)) next.delete(m);
      else next.add(m);
      return next;
    });

  const handleRun = async () => {
    setError(null);
    try {
      const target = targets.find((t) => keyOf(t) === selected);
      if (!target) throw new Error("Choose an index that contains documents.");
      if (modes.size === 0) throw new Error("Choose at least one search mode.");
      let threshold: number | null = null;
      if (thresholdText.trim() !== "") {
        threshold = Number(thresholdText);
        if (!Number.isFinite(threshold)) throw new Error("The score threshold must be a number.");
      }
      const body: EvalBody = {
        provider: target.provider,
        index_name: target.index_name,
        cases: parseCases(casesText),
        modes: ALL_MODES.filter((m) => modes.has(m)),
        k: parseIntStrict(k, "Results (K)", 1, 20),
        alpha,
        score_threshold: threshold,
        keyword_language: language,
        rerank,
      };
      setBusy(true);
      setResult(await runEvaluation(body));
    } catch (err) {
      setError(friendly(err));
    } finally {
      setBusy(false);
    }
  };

  if (loading) return <p className="text-sm text-slate-500">Loading…</p>;

  const shownCases = result
    ? result.cases.filter((c) => !onlyProblems || result.summaries.some((s) => !cellFor(c, s.mode).good))
    : [];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Evaluation Lab</h2>
        <p className="mt-1 text-slate-600">
          Replace "it looks good" with numbers: run a test set through vector, keyword and hybrid search and see which
          questions fail.
        </p>
      </div>

      {error && <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">{error}</p>}

      {targets.length === 0 ? (
        <Card title="Nothing to evaluate yet">
          <p className="text-sm text-slate-700">
            Index a document first: see the <Link to="/documents" className="font-medium text-cyan-700 underline">Document Library</Link>.
          </p>
        </Card>
      ) : (
        <Card title="1. Test set and settings">
          <div className="space-y-5">
            <div>
              <label htmlFor="e-target" className="mb-1 block text-sm font-medium text-slate-700">Database and index</label>
              <select id="e-target" value={selected} onChange={(e) => { setSelected(e.target.value); setResult(null); }} className={inputClass}>
                {targets.map((t) => (
                  <option key={keyOf(t)} value={keyOf(t)}>{t.provider} / {t.index_name} ({t.documents} documents, {t.chunks} chunks)</option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="e-cases" className="mb-1 block text-sm font-medium text-slate-700">
                Test questions (one per line, up to 50)
              </label>
              <textarea
                id="e-cases"
                rows={8}
                value={casesText}
                onChange={(e) => setCasesText(e.target.value)}
                spellCheck={false}
                placeholder={"question | expected document title | expected text snippet\nWhat is the refund period? | Terms | 30 days\nWho won the 1998 World Cup?\n# a line with no title and no snippet = unanswerable (the right result is nothing)"}
                className={`${inputClass} font-mono`}
              />
              <p className="mt-1 text-xs text-slate-500">
                A hit needs the expected document title and the snippet (whichever you give). Write questions the way a user would ask,
                not by copying words from the chunk: that would favour keyword search unfairly.
              </p>
            </div>

            <fieldset>
              <legend className="mb-1 text-sm font-semibold text-navy-900">Modes to compare</legend>
              <div className="flex flex-wrap gap-4">
                {ALL_MODES.map((m) => (
                  <label key={m} className="flex items-center gap-2 text-sm capitalize text-slate-700">
                    <input type="checkbox" className="h-4 w-4" checked={modes.has(m)} onChange={() => toggleMode(m)} />
                    {m}
                  </label>
                ))}
              </div>
            </fieldset>

            <div className="grid gap-4 sm:grid-cols-3">
              <div>
                <label htmlFor="e-k" className="mb-1 block text-sm font-medium text-slate-700">Results per question (K)</label>
                <input id="e-k" inputMode="numeric" value={k} onChange={(e) => setK(e.target.value)} className={`${inputClass} font-mono`} />
              </div>
              <div>
                <label htmlFor="e-th" className="mb-1 block text-sm font-medium text-slate-700">Vector score threshold (optional)</label>
                <input id="e-th" inputMode="decimal" value={thresholdText} onChange={(e) => setThresholdText(e.target.value)} placeholder="e.g. 0.35" className={`${inputClass} font-mono`} />
              </div>
              <div>
                <label htmlFor="e-lang" className="mb-1 block text-sm font-medium text-slate-700">Keyword language</label>
                <select id="e-lang" value={language} onChange={(e) => setLanguage(e.target.value as "english" | "simple")} className={inputClass}>
                  <option value="english">English (stemming)</option>
                  <option value="simple">Simple (any language)</option>
                </select>
              </div>
            </div>

            {modes.has("hybrid") && (
              <div>
                <label htmlFor="e-alpha" className="mb-1 block text-sm font-medium text-slate-700">
                  Hybrid weight: keywords {Math.round((1 - alpha) * 100)}% · vectors {Math.round(alpha * 100)}%
                </label>
                <input id="e-alpha" type="range" min={0} max={1} step={0.05} value={alpha} onChange={(e) => setAlpha(Number(e.target.value))} className="w-full" />
              </div>
            )}

            <label className="flex items-start gap-2 text-sm text-slate-700">
              <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} className="mt-0.5 h-4 w-4" />
              <span>
                Rerank with the cross-encoder
                <span className="block text-xs text-slate-500">English model. With many questions and modes this can take minutes on CPU. Try without it first.</span>
              </span>
            </label>

            <button type="button" onClick={handleRun} disabled={busy}
              className="inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60">
              <ClipboardCheck className="h-4 w-4" aria-hidden="true" />
              {busy ? "Evaluating… (this can take a while)" : "Run evaluation"}
            </button>
          </div>
        </Card>
      )}

      {result && (
        <Card title="2. Results">
          <div className="space-y-4" aria-live="polite">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[720px] text-left text-sm">
                <caption className="sr-only">Retrieval quality per search mode</caption>
                <thead>
                  <tr className="border-b border-slate-200 text-xs text-slate-500">
                    <th scope="col" className="py-2">Mode</th>
                    <th scope="col">Hit@{result.k} (95% interval)</th>
                    <th scope="col">MRR</th>
                    <th scope="col">Abstained (unanswerable)</th>
                    <th scope="col">Mean time / question</th>
                  </tr>
                </thead>
                <tbody>
                  {result.summaries.map((s) => (
                    <tr key={s.mode} className="border-b border-slate-100 align-top">
                      <th scope="row" className="py-2 font-medium capitalize">{s.mode}</th>
                      <td className="py-2">
                        {s.hit_rate === null ? (
                          <span className="text-xs text-slate-500">n/a</span>
                        ) : (
                          <>
                            <span className="font-mono text-xs">
                              {s.hits}/{s.answerable} = {pct(s.hit_rate)} ({pct(s.hit_ci_low)} to {pct(s.hit_ci_high)})
                            </span>
                            <div className="relative mt-1 h-2 w-40 rounded bg-slate-100" aria-hidden="true">
                              <div className="absolute h-2 rounded bg-cyan-300"
                                style={{ left: `${(s.hit_ci_low ?? 0) * 100}%`, width: `${((s.hit_ci_high ?? 0) - (s.hit_ci_low ?? 0)) * 100}%` }} />
                              <div className="absolute -top-0.5 h-3 w-0.5 bg-navy-900" style={{ left: `${s.hit_rate * 100}%` }} />
                            </div>
                          </>
                        )}
                      </td>
                      <td className="font-mono text-xs">{s.mrr ?? "n/a"}</td>
                      <td className="font-mono text-xs">
                        {s.abstain_rate === null ? "n/a" : `${s.abstained}/${s.unanswerable} = ${pct(s.abstain_rate)}`}
                      </td>
                      <td className="font-mono text-xs">{s.mean_ms} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {result.warnings.length > 0 && (
              <ul role="alert" className="list-disc space-y-1 rounded-xl bg-amber-50 p-4 pl-8 text-xs text-amber-900">
                {result.warnings.map((w, i) => (<li key={i}>{w}</li>))}
              </ul>
            )}

            <div>
              <div className="mb-2 flex items-center justify-between">
                <p className="text-sm font-semibold text-navy-900">Question by question</p>
                <label className="flex items-center gap-2 text-xs text-slate-600">
                  <input type="checkbox" className="h-4 w-4" checked={onlyProblems} onChange={(e) => setOnlyProblems(e.target.checked)} />
                  Show only questions with a problem
                </label>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[720px] text-left text-sm">
                  <caption className="sr-only">Result of each test question in each mode</caption>
                  <thead>
                    <tr className="border-b border-slate-200 text-xs text-slate-500">
                      <th scope="col" className="py-2">Question</th>
                      <th scope="col">Expected</th>
                      {result.summaries.map((s) => (<th key={s.mode} scope="col" className="capitalize">{s.mode}</th>))}
                    </tr>
                  </thead>
                  <tbody>
                    {shownCases.map((c, i) => (
                      <tr key={i} className="border-b border-slate-100 align-top">
                        <th scope="row" className="py-2 pr-3 text-xs font-medium text-slate-800">{c.question}</th>
                        <td className="pr-3 text-xs text-slate-600">
                          {c.answerable ? `${c.expected_title ?? "any document"}${c.expected_contains ? ` · "${c.expected_contains}"` : ""}` : "nothing (unanswerable)"}
                        </td>
                        {result.summaries.map((s) => {
                          const cell = cellFor(c, s.mode);
                          return (
                            <td key={s.mode} className="pr-3">
                              <span className={`inline-block rounded px-2 py-0.5 text-xs ${cell.good ? "bg-emerald-50 text-emerald-800" : "bg-red-50 text-red-700"}`}>
                                {cell.text}
                              </span>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-xl bg-slate-50 p-4 text-xs text-slate-600">
              <p className="mb-1 font-semibold text-navy-900">How to read this honestly</p>
              <ul className="list-disc space-y-1 pl-5">
                <li>If the intervals of two modes overlap, you have not shown that one is better. Add more questions.</li>
                <li>Abstain is "zero results". Vector mode without a threshold always returns K results, so it never abstains.</li>
                <li>Do not tune the threshold or weight on the same questions you report. Keep a second set for the final check.</li>
                <li>This measures retrieval only. A correct passage does not guarantee a correct LLM answer.</li>
                <li>Open every MISS: sometimes the test line is wrong (typo in the snippet), not the search.</li>
              </ul>
            </div>
          </div>
        </Card>
      )}

      <Card title="Core concepts">
        <div className="divide-y divide-slate-100">
          {[
            { title: "Hit@K and MRR", body: "Hit@K asks: is the right passage anywhere in the top K? MRR also rewards rank: first place scores 1, second 0.5, third 0.33, a miss 0. Hit@K is easy to read, MRR is sensitive to ordering, so look at both." },
            { title: "Why a confidence interval?", body: "With 10 questions, 8 hits could be luck. The 95% interval shows the range of true hit rates that fit your data. Wide interval means a small test set, not a bad system." },
            { title: "Unanswerable questions", body: "A good system also knows when to return nothing. Without such questions in the test set, a system that always returns something looks perfect." },
            { title: "Test set leakage", body: "If you write questions by copying words from the chunk, keyword search wins because of your wording, not its quality. Ask the way a real user would, and mix paraphrases with exact-string questions." },
            { title: "Tuning vs reporting", body: "Choosing alpha or a threshold to maximise this score and then quoting the score is optimistic, because you fitted the setting to these questions. Use one set to tune and a different one to report." },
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