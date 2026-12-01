import { useMemo, useState, type FormEvent } from "react";
import { Play } from "lucide-react";
import Vector2DPlot, { type PlotVector } from "../components/charts/Vector2DPlot";
import Card from "../components/common/Card";
import { vectorConcepts } from "../content/vectorConcepts";
import { runVectorOperation } from "../services/api";
import type { VectorOperation, VectorOperationResponse } from "../types/vectors";
import { getErrorMessage } from "../utils/errors";
import { formatNumber, formatVector, parseVector } from "../utils/vectors";

interface OperationConfig {
  id: VectorOperation;
  label: string;
  needsTwo: boolean;
  blurb: string;
}

const operations: OperationConfig[] = [
  { id: "info", label: "Dimensions", needsTwo: false, blurb: "Count how many numbers the vector has." },
  { id: "magnitude", label: "Magnitude", needsTwo: false, blurb: "Length of the vector." },
  { id: "normalize", label: "Normalize", needsTwo: false, blurb: "Rescale to length 1, keeping direction." },
  { id: "add", label: "Add", needsTwo: true, blurb: "A + B, position by position." },
  { id: "subtract", label: "Subtract", needsTwo: true, blurb: "A − B, position by position." },
  { id: "dot", label: "Dot product", needsTwo: true, blurb: "Multiply matching positions and add." },
];

const examples = [
  { label: "3-4-5 triangle", a: "3, 4", b: "1, 2" },
  { label: "Perpendicular", a: "1, 0", b: "0, 1" },
  { label: "Opposite", a: "1, 2", b: "-1, -2" },
  { label: "3-D", a: "1, 2, 3", b: "4, 5, 6" },
];

const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-sm focus:border-cyan-500";

export default function VectorFundamentals() {
  const [aText, setAText] = useState("3, 4");
  const [bText, setBText] = useState("1, 2");
  const [operation, setOperation] = useState<VectorOperation>("magnitude");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<VectorOperationResponse | null>(null);
  const [ran, setRan] = useState<{ a: number[]; b?: number[] } | null>(null);

  const current = operations.find((op) => op.id === operation)!;
  const aParsed = useMemo(() => parseVector(aText), [aText]);
  const bParsed = useMemo(() => parseVector(bText), [bText]);

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setError(null);

    if (aParsed.error) return setError(`Vector A: ${aParsed.error}`);
    if (current.needsTwo) {
      if (bParsed.error) return setError(`Vector B: ${bParsed.error}`);
      if (aParsed.values.length !== bParsed.values.length) {
        return setError(
          `Both vectors need the same number of dimensions (A has ${aParsed.values.length}, B has ${bParsed.values.length}).`
        );
      }
    }

    const a = aParsed.values;
    const b = current.needsTwo ? bParsed.values : undefined;

    setLoading(true);
    try {
      const data = await runVectorOperation(operation, a, b);
      setResponse(data);
      setRan({ a, b });
    } catch (err) {
      setResponse(null);
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  const plotVectors = useMemo<PlotVector[]>(() => {
    if (!response || !ran || ran.a.length !== 2) return [];
    const list: PlotVector[] = [{ label: "A", values: ran.a, color: "#0b1f4d" }];
    if (ran.b) list.push({ label: "B", values: ran.b, color: "#0891b2" });
    if (Array.isArray(response.result) && response.result.length === 2) {
      list.push({
        label: response.operation === "normalize" ? "unit" : "result",
        values: response.result,
        color: "#e11d48",
        dashed: true,
      });
    }
    return list;
  }, [response, ran]);

  const resultLabel = response
    ? operations.find((op) => op.id === response.operation)?.label ?? "Result"
    : "";

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Vector Fundamentals Lab</h2>
        <p className="mt-1 text-slate-600">
          Vectors are the language of embeddings. Experiment with them here before we use
          them for real AI work.
        </p>
      </div>

      <div className="grid gap-6 xl:grid-cols-2">
        {/* ---------- Lab ---------- */}
        <Card title="Interactive lab">
          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <p className="mb-2 text-sm font-medium text-slate-700">Try an example</p>
              <div className="flex flex-wrap gap-2">
                {examples.map((ex) => (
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
            </div>

            <div>
              <label htmlFor="vector-a" className="mb-1 block text-sm font-medium text-slate-700">
                Vector A
              </label>
              <input
                id="vector-a"
                value={aText}
                onChange={(e) => setAText(e.target.value)}
                className={inputClass}
                placeholder="e.g. 3, 4"
                aria-describedby="vector-a-dim"
              />
              <p id="vector-a-dim" className="mt-1 text-xs text-slate-500">
                {aParsed.error
                  ? aText.trim() ? aParsed.error : "Separate numbers with commas or spaces."
                  : `${aParsed.values.length} dimension${aParsed.values.length === 1 ? "" : "s"}`}
              </p>
            </div>

            <fieldset>
              <legend className="mb-2 text-sm font-medium text-slate-700">Operation</legend>
              <div className="flex flex-wrap gap-2" role="group" aria-label="Choose an operation">
                {operations.map((op) => (
                  <button
                    key={op.id}
                    type="button"
                    aria-pressed={operation === op.id}
                    onClick={() => setOperation(op.id)}
                    className={`rounded-lg px-3 py-1.5 text-sm font-medium ring-1 ${
                      operation === op.id
                        ? "bg-navy-900 text-white ring-navy-900"
                        : "bg-white text-slate-700 ring-slate-300 hover:bg-slate-50"
                    }`}
                  >
                    {op.label}
                  </button>
                ))}
              </div>
              <p className="mt-2 text-xs text-slate-500">{current.blurb}</p>
            </fieldset>

            {current.needsTwo && (
              <div>
                <label htmlFor="vector-b" className="mb-1 block text-sm font-medium text-slate-700">
                  Vector B
                </label>
                <input
                  id="vector-b"
                  value={bText}
                  onChange={(e) => setBText(e.target.value)}
                  className={inputClass}
                  placeholder="e.g. 1, 2"
                  aria-describedby="vector-b-dim"
                />
                <p id="vector-b-dim" className="mt-1 text-xs text-slate-500">
                  {bParsed.error
                    ? bText.trim() ? bParsed.error : "Separate numbers with commas or spaces."
                    : `${bParsed.values.length} dimension${bParsed.values.length === 1 ? "" : "s"}`}
                </p>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60"
            >
              <Play className="h-4 w-4" aria-hidden="true" />
              {loading ? "Calculating…" : "Calculate"}
            </button>

            {error && (
              <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">
                {error}
              </p>
            )}
          </form>
        </Card>

        {/* ---------- Result ---------- */}
        <Card title="Result">
          {!response && !loading && (
            <p className="rounded-xl border border-dashed border-slate-300 bg-slate-50 px-4 py-8 text-center text-sm text-slate-500">
              Choose an operation and press Calculate. The steps will appear here.
            </p>
          )}

          {response && (
            <div className="space-y-4" aria-live="polite">
              <div className="rounded-xl bg-navy-50 p-4">
                <p className="text-xs font-medium uppercase tracking-wide text-navy-600">
                  {resultLabel}
                </p>
                <p className="mt-1 break-all font-mono text-2xl font-bold text-navy-900">
                  {Array.isArray(response.result)
                    ? formatVector(response.result)
                    : formatNumber(response.result)}
                </p>
              </div>

              <div>
                <h3 className="text-sm font-semibold text-navy-900">Calculation steps</h3>
                <ol className="mt-2 list-decimal space-y-1 pl-5 text-sm text-slate-700">
                  {response.steps.map((step, i) => (
                    <li key={i} className="break-words font-mono text-xs leading-relaxed">{step}</li>
                  ))}
                </ol>
              </div>

              <div className="rounded-xl bg-cyan-50 p-4 text-sm text-slate-700">
                <p className="mb-1 font-semibold text-cyan-800">In plain language</p>
                {response.explanation}
              </div>

              {plotVectors.length > 0 && <Vector2DPlot vectors={plotVectors} />}
              {ran && ran.a.length !== 2 && (
                <p className="text-xs text-slate-500">
                  Plots are drawn only for 2-dimensional vectors. Try two numbers, like 3, 4.
                </p>
              )}
            </div>
          )}
        </Card>
      </div>

      {/* ---------- Concepts ---------- */}
      <Card title="Core concepts">
        <div className="divide-y divide-slate-100">
          {vectorConcepts.map((concept) => (
            <details key={concept.title} className="group py-3">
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