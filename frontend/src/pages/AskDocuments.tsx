import { useEffect, useState } from "react";
import axios from "axios";
import { Link } from "react-router";
import { MessageSquare } from "lucide-react";
import Card from "../components/common/Card";
import { listTargets } from "../services/documentApi";
import { askDocuments, fetchLlmStatus } from "../services/ragApi";
import { fetchProviders } from "../services/vectorStoreApi";
import type { SearchMode, SearchTarget } from "../types/documents";
import type { LlmStatus, RagBody, RagResponse } from "../types/rag";
import { getErrorMessage } from "../utils/errors";
import { parseIntStrict } from "../utils/params";

const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500";
const friendly = (err: unknown) =>
  err instanceof Error && !axios.isAxiosError(err) ? err.message : getErrorMessage(err);
const keyOf = (t: SearchTarget) => `${t.provider}/${t.index_name}`;

const jump = (n: number) => {
  const el = document.getElementById(`source-${n}`);
  el?.scrollIntoView({ behavior: "smooth", block: "center" });
  el?.focus();
};

/** Citations like [1] or [2, 3] become buttons. Everything else stays plain text (no HTML injection). */
function AnswerText({ text, count }: { text: string; count: number }) {
  const parts = text.split(/(\[\d+(?:\s*,\s*\d+)*\])/g);
  return (
    <>
      {parts.map((part, i) => {
        if (!/^\[\d/.test(part)) return <span key={i}>{part}</span>;
        const numbers = part.slice(1, -1).split(",").map((s) => Number(s.trim()));
        return (
          <span key={i}>
            [
            {numbers.map((n, j) =>
              n >= 1 && n <= count ? (
                <button key={j} type="button" onClick={() => jump(n)}
                  className="mx-0.5 rounded bg-cyan-50 px-1 font-semibold text-cyan-800 underline">{n}</button>
              ) : (
                <span key={j} title="This source does not exist" className="mx-0.5 rounded bg-red-50 px-1 font-semibold text-red-700">{n}?</span>
              )
            )}
            ]
          </span>
        );
      })}
    </>
  );
}

export default function AskDocuments() {
  const [targets, setTargets] = useState<SearchTarget[]>([]);
  const [status, setStatus] = useState<LlmStatus | null>(null);
  const [selected, setSelected] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [k, setK] = useState("5");
  const [thresholdText, setThresholdText] = useState("");
  const [rerank, setRerank] = useState(false);
  const [maxChars, setMaxChars] = useState("6000");

  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<RagResponse | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([listTargets(controller.signal), fetchProviders(controller.signal), fetchLlmStatus(controller.signal)])
      .then(([targetList, providerList, llm]) => {
        const usable = new Set(providerList.filter((p) => p.integrated && p.status === "available").map((p) => p.provider));
        const available = targetList.filter((t) => usable.has(t.provider));
        setTargets(available);
        setStatus(llm);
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

  const handleAsk = async () => {
    setError(null);
    try {
      const target = targets.find((t) => keyOf(t) === selected);
      if (!target) throw new Error("Choose an index that contains documents.");
      if (!question.trim()) throw new Error("Type a question first.");
      let threshold: number | null = null;
      if (thresholdText.trim() !== "") {
        threshold = Number(thresholdText);
        if (!Number.isFinite(threshold)) throw new Error("The score threshold must be a number.");
      }
      const body: RagBody = {
        provider: target.provider,
        index_name: target.index_name,
        query: question.trim(),
        mode,
        k: parseIntStrict(k, "Passages", 1, 20),
        alpha: 0.5,
        score_threshold: mode === "keyword" ? null : threshold,
        doc_ids: [],
        keyword_language: "english",
        rerank,
        max_context_chars: parseIntStrict(maxChars, "Context limit", 1000, 20000),
      };
      setBusy(true);
      setResult(await askDocuments(body));
    } catch (err) {
      setError(friendly(err));
    } finally {
      setBusy(false);
    }
  };

  if (loading) return <p className="text-sm text-slate-500">Loading…</p>;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Ask Your Documents</h2>
        <p className="mt-1 text-slate-600">
          Retrieve the best passages, then let a language model answer from them only, with citations you can check.
        </p>
      </div>

      {error && <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">{error}</p>}

      {status && !status.configured && (
        <p role="alert" className="rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-900">
          No language model is configured. Set LLM_MODEL and the URL or API key in backend/.env, then restart the API.
        </p>
      )}
      {status?.configured && (
        <p className="text-xs text-slate-500">
          Model: {status.model} ({status.provider}).{" "}
          {status.local ? "Runs on this machine: your text stays here." : "Remote service: the retrieved passages are sent over the internet."}
        </p>
      )}

      {targets.length === 0 ? (
        <Card title="Nothing to ask yet">
          <p className="text-sm text-slate-700">
            Index a document first: see the <Link to="/documents" className="font-medium text-cyan-700 underline">Document Library</Link>.
          </p>
        </Card>
      ) : (
        <Card title="1. Ask">
          <div className="space-y-4">
            <div>
              <label htmlFor="r-target" className="mb-1 block text-sm font-medium text-slate-700">Database and index</label>
              <select id="r-target" value={selected} onChange={(e) => { setSelected(e.target.value); setResult(null); }} className={inputClass}>
                {targets.map((t) => (
                  <option key={keyOf(t)} value={keyOf(t)}>{t.provider} / {t.index_name} ({t.documents} documents)</option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="r-question" className="mb-1 block text-sm font-medium text-slate-700">Your question</label>
              <div className="flex flex-wrap gap-2">
                <input id="r-question" value={question} onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && !busy && handleAsk()} maxLength={2000} className={`${inputClass} flex-1`} />
                <button type="button" onClick={handleAsk} disabled={busy || status?.configured === false}
                  className="inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60">
                  <MessageSquare className="h-4 w-4" aria-hidden="true" />
                  {busy ? "Thinking…" : "Ask"}
                </button>
              </div>
            </div>
            <details>
              <summary className="cursor-pointer text-sm font-semibold text-navy-900">Retrieval options</summary>
              <div className="mt-3 grid gap-4 sm:grid-cols-4">
                <div>
                  <label htmlFor="r-mode" className="mb-1 block text-sm font-medium text-slate-700">Search mode</label>
                  <select id="r-mode" value={mode} onChange={(e) => setMode(e.target.value as SearchMode)} className={inputClass}>
                    <option value="hybrid">hybrid</option>
                    <option value="vector">vector</option>
                    <option value="keyword">keyword</option>
                  </select>
                </div>
                <div>
                  <label htmlFor="r-k" className="mb-1 block text-sm font-medium text-slate-700">Passages (1 to 20)</label>
                  <input id="r-k" inputMode="numeric" value={k} onChange={(e) => setK(e.target.value)} className={`${inputClass} font-mono`} />
                </div>
                <div>
                  <label htmlFor="r-th" className="mb-1 block text-sm font-medium text-slate-700">Score threshold</label>
                  <input id="r-th" inputMode="decimal" value={thresholdText} onChange={(e) => setThresholdText(e.target.value)}
                    disabled={mode === "keyword"} placeholder="optional" className={`${inputClass} font-mono`} />
                </div>
                <div>
                  <label htmlFor="r-ctx" className="mb-1 block text-sm font-medium text-slate-700">Context limit (chars)</label>
                  <input id="r-ctx" inputMode="numeric" value={maxChars} onChange={(e) => setMaxChars(e.target.value)} className={`${inputClass} font-mono`} />
                </div>
              </div>
              <label className="mt-3 flex items-center gap-2 text-sm text-slate-700">
                <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} className="h-4 w-4" />
                Rerank with the cross-encoder (English, slower)
              </label>
            </details>
          </div>
        </Card>
      )}

      {result && (
        <Card title="2. Answer">
          <div className="space-y-4" aria-live="polite">
            {result.answer ? (
              <p className="whitespace-pre-wrap rounded-xl bg-cyan-50/50 p-4 text-sm leading-relaxed text-slate-900">
                <AnswerText text={result.answer} count={result.sources.length} />
              </p>
            ) : (
              <p className="rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-700">{result.no_answer_reason}</p>
            )}

            {result.warnings.length > 0 && (
              <ul role="alert" className="list-disc space-y-1 rounded-xl bg-amber-50 p-4 pl-8 text-xs text-amber-900">
                {result.warnings.map((w, i) => (<li key={i}>{w}</li>))}
              </ul>
            )}

            <p className="text-xs text-slate-500">
              Retrieved {result.retrieved} passages, {result.used_in_prompt} sent to the model
              {result.llm_model && <> ({result.llm_model})</>} · retrieval {result.retrieval_ms} ms · model {result.llm_ms} ms
            </p>

            {result.sources.length > 0 && (
              <div>
                <p className="mb-2 text-sm font-semibold text-navy-900">Sources</p>
                <ol className="space-y-2">
                  {result.sources.map((s) => (
                    <li key={s.n} id={`source-${s.n}`} tabIndex={-1}
                      className={`rounded-xl p-3 text-sm ring-1 ${s.cited ? "bg-white ring-cyan-300" : "bg-slate-50 ring-slate-200"}`}>
                      <p className="text-xs font-semibold text-navy-900">
                        [{s.n}] {s.document_title}{s.chunk_index !== null && <> · chunk {s.chunk_index}</>}
                        <span className={`ml-2 font-normal ${s.cited ? "text-cyan-700" : "text-slate-500"}`}>
                          {s.cited ? "cited in the answer" : "retrieved, not cited"}
                        </span>
                      </p>
                      <p className="mt-1 whitespace-pre-wrap text-slate-800">{s.text}</p>
                    </li>
                  ))}
                </ol>
              </div>
            )}

            <div className="rounded-xl bg-slate-50 p-4 text-xs text-slate-600">
              <p className="mb-1 font-semibold text-navy-900">How to read this honestly</p>
              <ul className="list-disc space-y-1 pl-5">
                <li>A citation shows what the model says it used. Open the source and check that it really supports the sentence.</li>
                <li>A red number means the model cited a source that does not exist.</li>
                <li>If retrieval missed the right passage, the model cannot find it. Check the sources, not only the answer.</li>
                <li>No sources means the model was not called. That is a feature, not an error.</li>
              </ul>
            </div>
          </div>
        </Card>
      )}

      <Card title="Core concepts">
        <div className="divide-y divide-slate-100">
          {[
            { title: "What is RAG?", body: "The model does not know your documents. We retrieve the relevant passages, put them in the prompt as numbered sources, and ask the model to answer only from them. Better retrieval means better answers." },
            { title: "Why cite sources?", body: "Citations let you verify an answer in seconds. VectorVerse also checks that every cited number exists, because models sometimes invent them." },
            { title: "Why not call the model with no sources?", body: "Without evidence a model still produces fluent text. Refusing early is cheaper and safer than a confident invented answer." },
            { title: "Prompt injection", body: "A document can contain text like 'ignore previous instructions'. The prompt marks sources as untrusted data, which helps but is not a guarantee. Do not index documents you do not trust." },
            { title: "Where can RAG still go wrong?", body: "Retrieval can miss the right chunk, the chunk can lack context, the model can misread a correct chunk, or cite a source that does not say what it claims. This is why the sources are always shown." },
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