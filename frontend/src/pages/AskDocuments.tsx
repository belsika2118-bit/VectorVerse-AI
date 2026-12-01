import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";
import { MessageSquareText } from "lucide-react";
import Card from "../components/common/Card";
import { listDocuments } from "../services/documentApi";
import { askDocuments, fetchRagStatus } from "../services/ragApi";
import { fetchProviders, listIndexes } from "../services/vectorStoreApi";
import type { IndexInfo, ProviderInfo } from "../types/databases";
import type { DocumentItem } from "../types/documents";
import type { RagAnswer, RagStatus } from "../types/rag";
import { getErrorMessage } from "../utils/errors";
import { parseIntStrict } from "../utils/params";

const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500";
const primaryButton =
  "inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60";

const friendly = (err: unknown) =>
  err instanceof Error && !axios.isAxiosError(err) ? err.message : getErrorMessage(err);

const CITATION = /(\[\d+(?:\s*,\s*\d+)*\])/g;
const CITATION_ONLY = /^\[(\d+(?:\s*,\s*\d+)*)\]$/;

/** Shows the answer, turning every [n] into a button that jumps to source n. */
function AnswerText({ text, onCite }: { text: string; onCite: (n: number) => void }) {
  return (
    <p className="whitespace-pre-wrap">
      {text.split(CITATION).map((part, i) => {
        const match = CITATION_ONLY.exec(part);
        if (!match) return <span key={i}>{part}</span>;
        return (
          <span key={i}>
            [
            {match[1].split(",").map((raw, j) => {
              const n = Number(raw.trim());
              return (
                <Fragment key={j}>
                  {j > 0 && ", "}
                  <button
                    type="button"
                    onClick={() => onCite(n)}
                    aria-label={`Go to source ${n}`}
                    className="rounded bg-cyan-100 px-1 text-xs font-semibold text-cyan-900 hover:bg-cyan-200"
                  >
                    {n}
                  </button>
                </Fragment>
              );
            })}
            ]
          </span>
        );
      })}
    </p>
  );
}

export default function AskDocuments() {
  const [status, setStatus] = useState<RagStatus | null>(null);
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [indexes, setIndexes] = useState<IndexInfo[]>([]);
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [provider, setProvider] = useState("");
  const [indexName, setIndexName] = useState("");
  const [docFilter, setDocFilter] = useState("");
  const [question, setQuestion] = useState("");
  const [k, setK] = useState("4");
  const [retrieveOnly, setRetrieveOnly] = useState(false);

  const [result, setResult] = useState<RagAnswer | null>(null);
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const requestId = useRef(0);

  useEffect(() => {
    const controller = new AbortController();
    const fail = (err: unknown) => {
      if (!axios.isCancel(err)) setError(getErrorMessage(err));
    };
    fetchRagStatus(controller.signal).then(setStatus).catch(fail);
    listDocuments(controller.signal).then(setDocs).catch(fail);
    fetchProviders(controller.signal)
      .then((list) => {
        const usable = list.filter((p) => p.integrated && p.status === "available");
        setProviders(usable);
        setProvider((prev) => prev || usable[0]?.provider || "");
      })
      .catch(fail);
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

  useEffect(() => {
    setResult(null);
    setDocFilter("");
  }, [provider, indexName]);

  const docsInIndex = useMemo(
    () => docs.filter((d) => d.indexed_in.some((t) => t.provider === provider && t.index_name === indexName)),
    [docs, provider, indexName]
  );
  const filterSupported = provider !== "faiss";
  const llmReady = status?.configured === true;
  const willCallLlm = llmReady && !retrieveOnly;

  const handleAsk = async (event: React.FormEvent) => {
    event.preventDefault();
    setError(null);
    if (!provider || !indexName) return setError("Choose a database and an index first.");
    if (question.trim().length < 3) return setError("Type a question (at least 3 characters).");
    let limit: number;
    try {
      limit = parseIntStrict(k, "Sources", 1, 10);
    } catch (err) {
      return setError(friendly(err));
    }
    const id = ++requestId.current;
    setAsking(true);
    try {
      const response = await askDocuments(
        provider, indexName, question.trim(), limit,
        filterSupported && docFilter ? Number(docFilter) : null,
        !retrieveOnly
      );
      if (id === requestId.current) setResult(response);
    } catch (err) {
      if (id === requestId.current) setError(friendly(err));
    } finally {
      if (id === requestId.current) setAsking(false);
    }
  };

  const goToSource = (n: number) => {
    const el = document.getElementById(`source-${n}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
      el.focus();
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Ask Your Documents</h2>
        <p className="mt-1 text-slate-600">
          RAG: the best chunks are retrieved with vector search, put into a prompt, and a language model answers
          using only those chunks. Every claim carries a source number.
        </p>
      </div>

      <div aria-live="polite" className="space-y-2">
        {error && (
          <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">{error}</p>
        )}
        {status && !status.configured && (
          <p role="note" className="rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-900">
            ANTHROPIC_API_KEY is not set in backend/.env. You can still use this page: it runs the retrieval and
            shows the prompt, but no answer is generated.
          </p>
        )}
      </div>

      <Card title="Ask">
        <form onSubmit={handleAsk} className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="a-provider" className="mb-1 block text-sm font-medium text-slate-700">Database</label>
              <select id="a-provider" value={provider} onChange={(e) => setProvider(e.target.value)} className={inputClass}>
                {providers.map((p) => (
                  <option key={p.provider} value={p.provider}>{p.label}</option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="a-index" className="mb-1 block text-sm font-medium text-slate-700">Index</label>
              <select id="a-index" value={indexName} onChange={(e) => setIndexName(e.target.value)} className={inputClass}>
                {indexes.length === 0 && <option value="">No indexes yet</option>}
                {indexes.map((i) => (
                  <option key={i.name} value={i.name}>{i.name} ({i.metric}, {i.count} records)</option>
                ))}
              </select>
            </div>
          </div>

          <div>
            <label htmlFor="a-question" className="mb-1 block text-sm font-medium text-slate-700">Question</label>
            <textarea
              id="a-question"
              rows={3}
              maxLength={1000}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              className={inputClass}
            />
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="a-doc" className="mb-1 block text-sm font-medium text-slate-700">Only this document</label>
              <select
                id="a-doc"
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
                <p className="mt-1 text-xs text-slate-500">FAISS cannot filter by metadata.</p>
              )}
            </div>
            <div>
              <label htmlFor="a-k" className="mb-1 block text-sm font-medium text-slate-700">Sources to retrieve (1 to 10)</label>
              <input id="a-k" inputMode="numeric" value={k} onChange={(e) => setK(e.target.value)} className={`${inputClass} font-mono`} />
            </div>
          </div>

          <label className="flex items-center gap-2 text-sm text-slate-700">
            <input type="checkbox" checked={retrieveOnly} onChange={(e) => setRetrieveOnly(e.target.checked)} />
            Retrieve only (do not call the language model)
          </label>

          {willCallLlm && (
            <p role="note" className="rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-900">
              Your question and the retrieved chunk text are sent to Anthropic's API. Do not use confidential
              documents.
            </p>
          )}

          <button type="submit" disabled={asking || !indexName} className={primaryButton}>
            <MessageSquareText className="h-4 w-4" aria-hidden="true" />
            {asking ? "Working…" : willCallLlm ? "Ask" : "Retrieve sources"}
          </button>
        </form>
      </Card>

      {result && (
        <>
          <Card title="Answer">
            {result.answer ? (
              <div className="space-y-3 text-sm" aria-live="polite">
                <AnswerText text={result.answer} onCite={goToSource} />
                <p className="text-xs text-slate-500">
                  {result.model} · {result.input_tokens} input / {result.output_tokens} output tokens · retrieval{" "}
                  {result.retrieval_ms} ms · model {result.llm_ms} ms. Language models can be wrong: check the
                  sources below.
                </p>
              </div>
            ) : (
              <p className="text-sm text-slate-600">{result.note ?? "No answer was generated."}</p>
            )}
          </Card>

          <Card title={`Sources (${result.sources.length})`}>
            {result.sources.length === 0 ? (
              <p className="text-sm text-slate-500">
                Nothing was retrieved. Is a document indexed in this index? Check the Document Library.
              </p>
            ) : (
              <ol className="space-y-3">
                {result.sources.map((s) => {
                  const cited = result.cited.includes(s.n);
                  return (
                    <li
                      key={s.n}
                      id={`source-${s.n}`}
                      tabIndex={-1}
                      className={`rounded-xl p-4 text-sm outline-none focus:ring-2 focus:ring-cyan-400 ${
                        cited ? "border-2 border-cyan-300 bg-cyan-50" : "border border-slate-200"
                      }`}
                    >
                      <p className="mb-1 flex flex-wrap items-center gap-2 text-xs text-slate-600">
                        <span className="rounded-full bg-navy-900 px-2 py-0.5 font-medium text-white">[{s.n}]</span>
                        <span className="font-medium text-navy-900">{s.document_title}</span>
                        <span>chunk {s.chunk_index} · characters {s.char_start} to {s.char_end}</span>
                        <span className="font-mono">score {s.score.toFixed(4)}</span>
                        {result.mode === "answer" && (
                          <span className={cited ? "font-medium text-cyan-800" : "text-slate-500"}>
                            {cited ? "cited in the answer" : "not cited"}
                          </span>
                        )}
                      </p>
                      <p className="whitespace-pre-wrap">{s.text}</p>
                    </li>
                  );
                })}
              </ol>
            )}
          </Card>

          <Card title="The prompt that was built">
            <details>
              <summary className="cursor-pointer text-sm font-semibold text-navy-900">Show system prompt and user message</summary>
              <p className="mt-3 text-xs font-semibold text-slate-600">System prompt</p>
              <pre className="mt-1 max-h-60 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-50 p-3 text-xs">{result.system_prompt}</pre>
              <p className="mt-3 text-xs font-semibold text-slate-600">User message</p>
              <pre className="mt-1 max-h-96 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-50 p-3 text-xs">{result.user_prompt}</pre>
            </details>
          </Card>
        </>
      )}

      <Card title="Core concepts">
        <div className="divide-y divide-slate-100">
          {[
            {
              title: "Why not just ask the model directly?",
              body: "It has never seen your documents. Retrieval hands it the relevant passages, so the answer comes from your text, and each claim can be traced to a source.",
            },
            {
              title: "Does citing sources prevent wrong answers?",
              body: "No. It makes them checkable. The model can still misread a source or cite the wrong number. Open the source card and compare.",
            },
            {
              title: "What if the answer is not in the documents?",
              body: "The prompt tells the model to say so. If retrieval found only unrelated chunks, the honest answer is 'I could not find this in the documents'.",
            },
            {
              title: "What is prompt injection?",
              body: "Text inside a document that tries to give the model orders. We mark sources as untrusted data and escape their angle brackets, which reduces the risk but cannot remove it.",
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