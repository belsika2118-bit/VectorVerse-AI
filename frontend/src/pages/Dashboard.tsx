import {
  BookOpenCheck,
  FileText,
  FlaskConical,
  GraduationCap,
  Trophy,
} from "lucide-react";
import { Link, useOutletContext } from "react-router";
import Card from "../components/common/Card";
import EmptyState from "../components/common/EmptyState";
import StatCard from "../components/common/StatCard";
import StatusPill from "../components/common/StatusPill";
import { useExperimentSummary } from "../hooks/useExperimentSummary";
import type { HealthState } from "../hooks/useHealth";

// Honest roadmap: reflects what is actually built in this project.
const roadmap = [
  { phase: 1, name: "Project foundation", done: true },
  { phase: 2, name: "PostgreSQL and migrations", done: true },
  { phase: 3, name: "Frontend dashboard", done: true },
  { phase: 4, name: "Vector Fundamentals Lab", done: true },
  { phase: 5, name: "Embedding Generation Studio", done: false },
  { phase: 6, name: "Similarity Search Playground", done: false },
];

export default function Dashboard() {
  const { status, health, errorMessage } = useOutletContext<HealthState>();
  const experiments = useExperimentSummary();

  const experimentValue = experiments.summary ? String(experiments.summary.total) : "—";
  const experimentHint = experiments.error
    ? "Unavailable: " + experiments.error
    : "Recorded by the labs";

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Welcome to VectorVerse AI</h2>
        <p className="mt-1 text-slate-600">
          Learn vector databases by building and experimenting with them.
        </p>
      </div>

      {/* "—" means: no data source exists yet for that stat. */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
        <StatCard label="Total lessons" value="—" hint="Available in Phase 16" icon={GraduationCap} />
        <StatCard label="Completed lessons" value="—" hint="Available in Phase 16" icon={BookOpenCheck} />
        <StatCard label="Quiz scores" value="—" hint="Available in Phase 16" icon={Trophy} />
        <StatCard label="Experiments run" value={experimentValue} hint={experimentHint} icon={FlaskConical} />
        <StatCard label="Documents indexed" value="—" hint="Available in Phase 11" icon={FileText} />
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="System status" className="lg:col-span-1">
          {status === "loading" && <p className="text-sm text-slate-500">Checking backend…</p>}

          {status === "error" && (
            <p role="alert" className="text-sm font-medium text-red-700">
              {errorMessage}
            </p>
          )}

          {status === "success" && health && (
            <dl className="space-y-3 text-sm">
              <div className="flex items-center justify-between">
                <dt className="text-slate-500">API</dt>
                <dd><StatusPill label="Online" tone="ok" /></dd>
              </div>
              <div className="flex items-center justify-between">
                <dt className="text-slate-500">PostgreSQL</dt>
                <dd>
                  <StatusPill
                    label={health.database === "connected" ? "Connected" : "Unavailable"}
                    tone={health.database === "connected" ? "ok" : "bad"}
                  />
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Version</dt>
                <dd className="font-medium">{health.version}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Python</dt>
                <dd className="font-medium">{health.python_version}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-500">Environment</dt>
                <dd className="font-medium">{health.environment}</dd>
              </div>
            </dl>
          )}
        </Card>

        <Card title="Build roadmap" className="lg:col-span-2">
          <ol className="space-y-2">
            {roadmap.map((step) => (
              <li
                key={step.phase}
                className="flex items-center justify-between rounded-xl bg-slate-50 px-4 py-2.5 text-sm"
              >
                <span>
                  <span className="font-semibold text-navy-900">Phase {step.phase}</span>
                  <span className="ml-2 text-slate-600">{step.name}</span>
                </span>
                <StatusPill
                  label={step.done ? "Done" : "Upcoming"}
                  tone={step.done ? "ok" : "pending"}
                />
              </li>
            ))}
          </ol>
        </Card>

        <Card
          title="Recent experiments"
          action={
            <Link to="/vectors" className="text-sm font-medium text-cyan-700 hover:underline">
              Open Vector Lab
            </Link>
          }
        >
          {experiments.loading && <p className="text-sm text-slate-500">Loading…</p>}
          {!experiments.loading && experiments.error && (
            <p role="alert" className="text-sm text-red-700">{experiments.error}</p>
          )}
          {!experiments.loading && !experiments.error && experiments.summary?.recent.length === 0 && (
            <EmptyState message="No experiments yet. Try the Vector Fundamentals lab." />
          )}
          {experiments.summary && experiments.summary.recent.length > 0 && (
            <ul className="space-y-2 text-sm">
              {experiments.summary.recent.map((item) => (
                <li key={item.id} className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2">
                  <span className="font-medium text-navy-900">{item.name}</span>
                  <span className="text-xs text-slate-500">
                    {new Date(item.created_at).toLocaleString()}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </Card>

        <Card title="Recent searches">
          <EmptyState message="No searches yet. Semantic search arrives in Phase 12." />
        </Card>

        <Card title="Recent benchmark runs">
          <EmptyState message="No benchmark runs yet. The Benchmark Center arrives in Phase 14." />
        </Card>

        <Card title="Learning progress" className="lg:col-span-3">
          <EmptyState message="Lesson tracking arrives in Phase 16." />
          <Link
            to="/settings"
            className="mt-4 inline-block text-sm font-medium text-cyan-700 hover:underline"
          >
            View backend settings
          </Link>
        </Card>
      </div>
    </div>
  );
}