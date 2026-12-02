import type { EvalBody, EvalResponse } from "../types/evaluation";
import { api } from "./api";

const LONG_TIMEOUT_MS = 600_000; // up to 150 searches, and reranking on CPU can be slow

export async function runEvaluation(body: EvalBody): Promise<EvalResponse> {
  return (await api.post<EvalResponse>("/evaluation/retrieval", body, { timeout: LONG_TIMEOUT_MS })).data;
}