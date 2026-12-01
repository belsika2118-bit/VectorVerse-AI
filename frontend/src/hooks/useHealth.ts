import { useCallback, useEffect, useState } from "react";
import axios from "axios";
import { fetchHealth } from "../services/api";
import type { HealthResponse } from "../types/health";

export type HealthStatus = "loading" | "success" | "error";

export function useHealth() {
  const [status, setStatus] = useState<HealthStatus>("loading");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState("");

  const refresh = useCallback(async (signal?: AbortSignal) => {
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
    refresh(controller.signal);
    return () => controller.abort();
  }, [refresh]);

  return { status, health, errorMessage, refresh };
}

/** The value shared with pages through the layout's Outlet context. */
export type HealthState = ReturnType<typeof useHealth>;