interface StatusPillProps {
  label: string;
  tone: "ok" | "bad" | "pending";
}

const tones = {
  ok: "bg-emerald-50 text-emerald-700 ring-emerald-200",
  bad: "bg-red-50 text-red-700 ring-red-200",
  pending: "bg-slate-100 text-slate-600 ring-slate-200",
} as const;

const dots = {
  ok: "bg-emerald-500",
  bad: "bg-red-500",
  pending: "bg-slate-400",
} as const;

export default function StatusPill({ label, tone }: StatusPillProps) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ring-1 ${tones[tone]}`}
    >
      <span className={`h-2 w-2 rounded-full ${dots[tone]}`} aria-hidden="true" />
      {label}
    </span>
  );
}