import { useCallback, useEffect, useState } from "react";
import axios from "axios";
import { fetchHealth } from "./services/api";
import type { HealthResponse } from "./types/health";

type Status = "loading" | "success" | "error";

export default function App() {
  const [status, setStatus] = useState<Status>("loading");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string>("");

  const checkBackend = useCallback(async (signal?: AbortSignal) => {
    setStatus("loading");
    setErrorMessage("");
    try {
      const data = await fetchHealth(signal);
      setHealth(data);
      setStatus("success");
    } catch (err) {
      if (axios.isCancel(err)) return;
      setHealth(null);
      setErrorMessage(
        axios.isAxiosError(err) && !err.response
          ? "Cannot reach the backend. Is Uvicorn running on port 8000?"
          : "The backend returned an error."
      );
      setStatus("error");
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    checkBackend(controller.signal);
    return () => controller.abort();
  }, [checkBackend]);

  return (
    <main className="page">
      <header>
        <h1>VectorVerse AI</h1>
        <p className="subtitle">
          Intelligent Vector Database Learning &amp; Semantic Search Platform
        </p>
      </header>

      <section className="card" aria-live="polite">
        <h2>Backend connection</h2>

        {status === "loading" && <p>Checking backend…</p>}

        {status === "error" && (
          <p className="error" role="alert">
            {errorMessage}
          </p>
        )}

        {status === "success" && health && (
          <>
            <p className="ok">Connected to {health.app_name} API</p>
            <table>
              <tbody>
                <tr><th>Status</th><td>{health.status}</td></tr>
                <tr><th>Version</th><td>{health.version}</td></tr>
                <tr><th>Environment</th><td>{health.environment}</td></tr>
                <tr><th>Python</th><td>{health.python_version}</td></tr>
                <tr><th>Database</th><td>{health.database}</td></tr>
                <tr><th>Server time</th><td>{new Date(health.server_time).toLocaleString()}</td></tr>
              </tbody>
            </table>
          </>
        )}

        <button onClick={() => checkBackend()} disabled={status === "loading"}>
          Check again
        </button>
      </section>
    </main>
  );
}