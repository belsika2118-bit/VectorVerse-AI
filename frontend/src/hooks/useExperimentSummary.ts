import { useEffect, useState } from "react";
import axios from "axios";
import { fetchExperimentSummary } from "../services/api";
import type { ExperimentSummary } from "../types/vectors";
import { getErrorMessage } from "../utils/errors";

export function useExperimentSummary() {
  const [summary, setSummary] = useState<ExperimentSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
    
  useEffect(() => {
    const controller = new AbortController();

    async function load() {
      try {
        const data = await fetchExperimentSummary(controller.signal);
        setSummary(data);
        setError("");
        setLoading(false);
      } catch (err) {
        if (axios.isCancel(err)) return;
        setError(getErrorMessage(err));
        setLoading(false);
      }
    }

    load();
    return () => controller.abort();
  }, []);

  return { summary, loading, error };
}