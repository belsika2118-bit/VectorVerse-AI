import { useCallback, useEffect, useMemo, useState } from "react";
import axios from "axios";
import { GitCompareArrows, Sparkles } from "lucide-react";
import Card from "../components/common/Card";
import { embeddingConcepts } from "../content/embeddingConcepts";
import { compareSentences, fetchEmbeddingModels, generateEmbeddings } from "../services/api";
import type {
  CompareResponse,
  EmbeddingItem,
  EmbedResponse,
  ModelInfo,
} from "../types/embeddings";
import { getErrorMessage } from "../utils/errors";

const MAX_SENTENCES = 10;
const MAX_CHARS = 1000;
const PREVIEW_COUNT = 20;

const examples = [
  {
    label: "Cats vs finance",
    text: "The cat sits on the mat\nA kitten is resting on the rug\nStock markets fell sharply today",
  },
  {
    label: "Paraphrases",
    text: "How do I reset my password?\nI forgot my login credentials\nWhat is the capital of France?",
  },
  {
    label: "Word order",
    text: "The dog bit the man\nThe man bit the dog\nA canine attacked a person",
  },
];

function formatValue(x: number): string {
  return x.toFixed(4);
}

function shorten(text: string, max = 40): string {
  return text.length > max ? text.slice(0, max - 1) + "…" : text;
}

/** A row of tiny squares, one per vector value. Cyan = positive, rose = negative. */
function ValueStrip({ values }: { values: number[] }) {
  const maxAbs = Math.max(1e-9, ...values.map((v) => Math.abs(v)));
  return (
    <div className="flex flex-wrap gap-px" aria-hidden="true">
      {values.map((v, i) => (
        <span
          key={i}
          title={`[${i}] ${formatValue(v)}`}
          className="h-2.5 w-2.5 rounded-[2px]"
          style={{
            backgroundColor:
              v >= 0
                ? `rgba(8,145,178,${0.15 + 0.85 * (Math.abs(v) / maxAbs)})`
                : `rgba(225,29,72,${0.15 + 0.85 * (Math.abs(v) / maxAbs)})`,
          }}
        />
      ))}
    </div>
  );
}

function EmbeddingCard({ item, index }: { item: EmbeddingItem; index: number }) {
  const [showAll, setShowAll] = useState(false);
  const shown = showAll ? item.values : item.values.slice(0, PREVIEW_COUNT);

  return (
    <li className="rounded-xl bg-slate-50 p-4">
      <p className="text-sm font-semibold text-navy-900">
        S{index + 1}: <span className="font-normal text-slate-700">{item.text}</span>
      </p>

      <dl className="mt-2 flex flex-wrap gap-x-6 gap-y-1 text-xs text-slate-600">
        <div><dt className="inline">Dimension: </dt><dd className="inline font-semibold">{item.dimension}</dd></div>
        <div><dt className="inline">Tokens: </dt><dd className="inline font-semibold">{item.token_count}</dd></div>
        <div><dt className="inline">Vector length: </dt><dd className="inline font-semibold">{item.norm.toFixed(4)}</dd></div>
      </dl>

      {item.truncated && (
        <p role="alert" className="mt-2 rounded-lg bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-800">
          This text is longer than the model's token limit. The extra tokens were ignored.
        </p>
      )}

      <div className="mt-3">
        <ValueStrip values={item.values} />
      </div>

      <p className="mt-3 break-words font-mono text-xs leading-relaxed text-slate-700">
        [{shown.map(formatValue).join(", ")}
        {!showAll && item.values.length > PREVIEW_COUNT ? ", …" : ""}]
      </p>

      {item.values.length > PREVIEW_COUNT && (
        <button
          type="button"
          onClick={() => setShowAll((s) => !s)}
          className="mt-2 text-xs font-medium text-cyan-700 hover:underline"
        >
          {showAll ? "Show first 20 only" : `Show all ${item.values.length} values`}
        </button>
      )}
    </li>
  );
}

function SimilarityMatrix({ result }: { result: CompareResponse }) {
  return (
    <div className="overflow-x-auto">
      <table className="border-separate border-spacing-1 text-xs">
        <caption className="sr-only">Cosine similarity between every pair of sentences</caption>
        <thead>
          <tr>
            <td />
            {result.texts.map((_, j) => (
              <th key={j} scope="col" className="px-2 py-1 text-slate-600">S{j + 1}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {result.matrix.map((row, i) => (
            <tr key={i}>
              <th scope="row" className="px-2 py-1 text-slate-600">S{i + 1}</th>
              {row.map((value, j) => {
                const alpha = Math.min(1, Math.abs(value));
                return (
                  <td
                    key={j}
                    className="h-11 w-14 rounded-lg text-center font-mono font-semibold"
                    style={{
                      backgroundColor:
                        value >= 0 ? `rgba(8,145,178,${alpha})` : `rgba(225,29,72,${alpha})`,
                      color: alpha > 0.5 ? "#ffffff" : "#0f172a",
                    }}
                  >
                    {value.toFixed(2)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function EmbeddingStudio() {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelId, setModelId] = useState("");
  const [text, setText] = useState(examples[0].text);
  const [busy, setBusy] = useState<"generate" | "compare" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [embedResult, setEmbedResult] = useState<EmbedResponse | null>(null);
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);

  const refreshModels = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await fetchEmbeddingModels(signal);
      setModels(data.models);
      setModelId((previous) => previous || data.default_model_id);
    } catch (err) {
      if (axios.isCancel(err)) return;
      setError(getErrorMessage(err));
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    refreshModels(controller.signal);
    return () => controller.abort();
  }, [refreshModels]);

  const sentences = useMemo(
    () => text.split("\n").map((line) => line.trim()).filter(Boolean),
    [text]
  );
  const selectedModel = models.find((m) => m.model_id === modelId);

  const validate = (): string | null => {
    if (sentences.length === 0) return "Enter at least one sentence.";
    if (sentences.length > MAX_SENTENCES) return `Use at most ${MAX_SENTENCES} sentences.`;
    if (sentences.some((s) => s.length > MAX_CHARS)) {
      return `Each sentence can have at most ${MAX_CHARS} characters.`;
    }
    return null;
  };

  const run = async (kind: "generate" | "compare") => {
    setError(null);
    const problem = validate();
    if (problem) return setError(problem);
    if (kind === "compare" && sentences.length < 2) {
      return setError("Enter at least two sentences (one per line) to compare.");
    }

    setBusy(kind);
    try {
      if (kind === "generate") {
        setEmbedResult(await generateEmbeddings(sentences, modelId));
      } else {
        setCompareResult(await compareSentences(sentences, modelId));
      }
      refreshModels(); // the model is now loaded, so its dimension is known
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setBusy(null);
    }
  };

  const busyMessage =
    busy && selectedModel && !selectedModel.loaded
      ? `Loading ${selectedModel.label}. The first use downloads about ${selectedModel.approx_size_mb} MB, so this can take a few minutes…`
      : busy
        ? "Working…"
        : null;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Embedding Generation Studio</h2>
        <p className="mt-1 text-slate-600">
          Turn sentences into real vectors using a Sentence Transformers model running on
          your own machine.
        </p>
      </div>

      <Card title="Input">
        <div className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2">
            <div>
              <label htmlFor="model" className="mb-1 block text-sm font-medium text-slate-700">
                Embedding model
              </label>
              <select
                id="model"
                value={modelId}
                onChange={(e) => setModelId(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500"
              >
                {models.map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>

            {selectedModel && (
              <div className="rounded-xl bg-slate-50 p-3 text-xs text-slate-600">
                <p>{selectedModel.description}</p>
                <p className="mt-1">
                  Languages: <strong>{selectedModel.languages}</strong> · Download: about{" "}
                  <strong>{selectedModel.approx_size_mb} MB</strong>
                </p>
                <p className="mt-1">
                  {selectedModel.loaded
                    ? `Loaded. Output dimension: ${selectedModel.dimension ?? "unknown"}`
                    : "Not loaded yet. The dimension is shown after the first run."}
                </p>
              </div>
            )}
          </div>

          <div>
            <p className="mb-2 text-sm font-medium text-slate-700">Try an example</p>
            <div className="flex flex-wrap gap-2">
              {examples.map((ex) => (
                <button
                  key={ex.label}
                  type="button"
                  onClick={() => setText(ex.text)}
                  className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700 hover:bg-cyan-50 hover:text-cyan-700"
                >
                  {ex.label}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label htmlFor="sentences" className="mb-1 block text-sm font-medium text-slate-700">
              Sentences (one per line, up to {MAX_SENTENCES})
            </label>
            <textarea
              id="sentences"
              rows={5}
              value={text}
              onChange={(e) => setText(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500"
            />
            <p className="mt-1 text-xs text-slate-500">
              {sentences.length} sentence{sentences.length === 1 ? "" : "s"}
            </p>
          </div>

          <div className="flex flex-wrap gap-3">
            <button
              type="button"
              onClick={() => run("generate")}
              disabled={busy !== null || !modelId}
              className="inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60"
            >
              <Sparkles className="h-4 w-4" aria-hidden="true" />
              {busy === "generate" ? "Generating…" : "Generate embeddings"}
            </button>
            <button
              type="button"
              onClick={() => run("compare")}
              disabled={busy !== null || !modelId}
              className="inline-flex items-center gap-2 rounded-lg bg-white px-4 py-2 text-sm font-medium text-navy-900 ring-1 ring-slate-300 hover:bg-slate-50 disabled:opacity-60"
            >
              <GitCompareArrows className="h-4 w-4" aria-hidden="true" />
              {busy === "compare" ? "Comparing…" : "Compare sentences"}
            </button>
          </div>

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

      {embedResult && (
        <Card title="Embeddings">
          <div className="mb-4 rounded-xl bg-navy-50 p-4 text-sm text-slate-700">
            <p>
              Model <span className="font-mono text-xs">{embedResult.model_id}</span> produced{" "}
              <strong>{embedResult.dimension}-dimensional</strong> vectors (read from the real
              output). Token limit: <strong>{embedResult.max_seq_length ?? "unknown"}</strong>.
              Encoding took <strong>{embedResult.encode_ms} ms</strong>; model load/lookup took{" "}
              <strong>{embedResult.model_load_ms} ms</strong>.
            </p>
            <p className="mt-2 text-xs text-slate-600">
              Each square is one number of the vector: cyan is positive, rose is negative, and
              a darker color means a larger absolute value. The numbers carry meaning only
              together, not one by one.
            </p>
          </div>
          <ul className="space-y-3">
            {embedResult.items.map((item, i) => (
              <EmbeddingCard key={i} item={item} index={i} />
            ))}
          </ul>
        </Card>
      )}

      {compareResult && (
        <Card title="Sentence similarity (cosine)">
          <div className="grid gap-6 lg:grid-cols-2">
            <div>
              <SimilarityMatrix result={compareResult} />
              <ol className="mt-4 space-y-1 text-xs text-slate-600">
                {compareResult.texts.map((t, i) => (
                  <li key={i}><strong>S{i + 1}</strong>: {t}</li>
                ))}
              </ol>
            </div>

            <div>
              <h3 className="text-sm font-semibold text-navy-900">Pairs, most similar first</h3>
              <ol className="mt-2 space-y-2">
                {compareResult.pairs.map((p) => (
                  <li
                    key={`${p.a_index}-${p.b_index}`}
                    className="flex items-center justify-between gap-3 rounded-lg bg-slate-50 px-3 py-2 text-xs"
                  >
                    <span className="text-slate-700">
                      S{p.a_index + 1} ↔ S{p.b_index + 1}
                      <span className="ml-2 text-slate-500">
                        {shorten(compareResult.texts[p.a_index], 22)} / {shorten(compareResult.texts[p.b_index], 22)}
                      </span>
                    </span>
                    <span className="font-mono text-sm font-bold text-navy-900">
                      {p.cosine.toFixed(3)}
                    </span>
                  </li>
                ))}
              </ol>
              <p className="mt-4 rounded-xl bg-cyan-50 p-3 text-xs text-slate-700">
                <strong className="text-cyan-800">How to read this:</strong> cosine similarity
                compares the <em>direction</em> of two vectors. Values near 1 mean very
                similar meaning, values near 0 mean unrelated, and negative values mean
                opposite directions (rare for sentences). Exact numbers depend on the model,
                so only compare scores from the same model. Phase 6 covers all the metrics
                in detail.
              </p>
            </div>
          </div>
        </Card>
      )}

      <Card title="Core concepts">
        <div className="divide-y divide-slate-100">
          {embeddingConcepts.map((concept) => (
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