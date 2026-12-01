import type { ParamSpec } from "../../types/databases";

interface ParamInputsProps {
  idPrefix: string;
  specs: ParamSpec[];
  values: Record<string, string>;
  onChange: (key: string, value: string) => void;
}

export default function ParamInputs({ idPrefix, specs, values, onChange }: ParamInputsProps) {
  if (specs.length === 0) {
    return <p className="text-xs text-slate-500">This index type has no parameters.</p>;
  }
  return (
    <div className="grid gap-3 sm:grid-cols-2">
      {specs.map((spec) => (
        <div key={spec.key}>
          <label
            htmlFor={`${idPrefix}-${spec.key}`}
            className="mb-1 block text-xs font-medium text-slate-700"
          >
            {spec.label}{" "}
            <span className="font-normal text-slate-500">
              ({spec.stage === "build" ? "set at build" : "used per search"})
            </span>
          </label>
          <input
            id={`${idPrefix}-${spec.key}`}
            inputMode="numeric"
            value={values[spec.key] ?? ""}
            onChange={(e) => onChange(spec.key, e.target.value)}
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-sm focus:border-cyan-500"
          />
          <p className="mt-1 text-[11px] text-slate-500">
            {spec.min} to {spec.max}. {spec.help}
          </p>
        </div>
      ))}
    </div>
  );
}