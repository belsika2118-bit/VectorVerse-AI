import { useId } from "react";

export interface PlotVector {
  label: string;
  values: number[]; // must have exactly 2 values
  color: string;
  dashed?: boolean;
}

interface Vector2DPlotProps {
  vectors: PlotVector[];
}

const SIZE = 340;
const CENTER = SIZE / 2;
const PADDING = 30;

export default function Vector2DPlot({ vectors }: Vector2DPlotProps) {
  const uid = useId().replace(/:/g, "");

  const maxAbs = Math.max(1, ...vectors.flatMap((v) => v.values.map((x) => Math.abs(x))));
  const coarse = Math.ceil(maxAbs);
  const step = coarse <= 10 ? 1 : Math.ceil(coarse / 5);
  const range = Math.ceil(maxAbs / step) * step;
  const scale = (CENTER - PADDING) / range;

  const toX = (x: number) => CENTER + x * scale;
  const toY = (y: number) => CENTER - y * scale;

  const ticks: number[] = [];
  for (let t = -range; t <= range; t += step) ticks.push(t);

  const description = vectors
    .map((v) => `${v.label} = [${v.values.map((x) => Number(x.toPrecision(4))).join(", ")}]`)
    .join("; ");

  return (
    <figure className="m-0">
      <svg
        viewBox={`0 0 ${SIZE} ${SIZE}`}
        className="w-full max-w-sm rounded-xl bg-slate-50 ring-1 ring-slate-200"
        role="img"
        aria-label={`2D plot of vectors: ${description}`}
      >
        <defs>
          {vectors.map((v, i) => (
            <marker
              key={v.label}
              id={`${uid}-arrow-${i}`}
              viewBox="0 0 10 10"
              refX="9"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path d="M0,0 L10,5 L0,10 z" fill={v.color} />
            </marker>
          ))}
        </defs>

        {ticks.map((t) => (
          <g key={t}>
            <line
              x1={toX(t)} y1={PADDING / 2} x2={toX(t)} y2={SIZE - PADDING / 2}
              stroke={t === 0 ? "#64748b" : "#e2e8f0"} strokeWidth={t === 0 ? 1.5 : 1}
            />
            <line
              x1={PADDING / 2} y1={toY(t)} x2={SIZE - PADDING / 2} y2={toY(t)}
              stroke={t === 0 ? "#64748b" : "#e2e8f0"} strokeWidth={t === 0 ? 1.5 : 1}
            />
            {t !== 0 && (
              <>
                <text x={toX(t)} y={CENTER + 13} fontSize="9" textAnchor="middle" fill="#64748b">{t}</text>
                <text x={CENTER - 5} y={toY(t) + 3} fontSize="9" textAnchor="end" fill="#64748b">{t}</text>
              </>
            )}
          </g>
        ))}

        {vectors.map((v, i) => (
          <g key={v.label}>
            <line
              x1={CENTER} y1={CENTER} x2={toX(v.values[0])} y2={toY(v.values[1])}
              stroke={v.color} strokeWidth="2.5"
              strokeDasharray={v.dashed ? "6 4" : undefined}
              markerEnd={`url(#${uid}-arrow-${i})`}
            />
            <text
              x={toX(v.values[0]) + 8} y={toY(v.values[1]) - 8}
              fontSize="12" fontWeight="700" fill={v.color}
            >
              {v.label}
            </text>
          </g>
        ))}
      </svg>

      <figcaption className="mt-2 space-y-1 text-xs text-slate-600">
        {vectors.map((v) => (
          <p key={v.label}>
            <span className="font-semibold" style={{ color: v.color }}>{v.label}</span>
            {" = ["}{v.values.map((x) => Number(x.toPrecision(4))).join(", ")}{"]"}
          </p>
        ))}
      </figcaption>
    </figure>
  );
}