import { useOutletContext } from "react-router";
import Card from "../components/common/Card";
import type { HealthState } from "../hooks/useHealth";

export default function Settings() {
  const { status, health, errorMessage, refresh } = useOutletContext<HealthState>();
  const apiBaseUrl = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api";

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <Card
        title="Backend connection"
        action={
          <button
            type="button"
            onClick={() => refresh()}
            disabled={status === "loading"}
            className="rounded-lg bg-navy-900 px-3 py-1.5 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60"
          >
            {status === "loading" ? "Checking…" : "Check again"}
          </button>
        }
      >
        <dl className="divide-y divide-slate-100 text-sm">
          <div className="flex justify-between py-2.5">
            <dt className="text-slate-500">API base URL</dt>
            <dd className="font-mono">{apiBaseUrl}</dd>
          </div>
          {status === "error" && (
            <div role="alert" className="py-2.5 font-medium text-red-700">
              {errorMessage}
            </div>
          )}
          {status === "success" && health && (
            <>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Application</dt>
                <dd>{health.app_name} v{health.version}</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Environment</dt>
                <dd>{health.environment}</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">PostgreSQL</dt>
                <dd>{health.database}</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Server time</dt>
                <dd>{new Date(health.server_time).toLocaleString()}</dd>
              </div>
            </>
          )}
        </dl>
      </Card>

      <Card title="About secrets">
        <p className="text-sm text-slate-600">
          API keys (for example Pinecone) are never entered or stored in the browser. They are
          configured in the backend's <code className="rounded bg-slate-100 px-1">.env</code> file,
          and this page will only show whether a connection works.
        </p>
      </Card>
    </div>
  );
}