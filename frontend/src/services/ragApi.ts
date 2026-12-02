import type { LlmStatus, RagBody, RagResponse } from "../types/rag";
import { api } from "./api";

const LONG_TIMEOUT_MS = 180_000; // a local model can be slow on CPU

export async function askDocuments(body: RagBody): Promise<RagResponse> {
  return (await api.post<RagResponse>("/rag/ask", body, { timeout: LONG_TIMEOUT_MS })).data;
}

export async function fetchLlmStatus(signal?: AbortSignal): Promise<LlmStatus> {
  return (await api.get<LlmStatus>("/rag/status", { signal })).data;
}