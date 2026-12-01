import type { RagAnswer, RagStatus } from "../types/rag";
import { api } from "./api";

const LONG_TIMEOUT_MS = 120_000; // embedding model load + LLM call

export async function fetchRagStatus(signal?: AbortSignal): Promise<RagStatus> {
  return (await api.get<RagStatus>("/rag/status", { signal })).data;
}

export async function askDocuments(
  provider: string,
  indexName: string,
  question: string,
  k: number,
  docId: number | null,
  useLlm: boolean
): Promise<RagAnswer> {
  const response = await api.post<RagAnswer>(
    "/rag/answer",
    { provider, index_name: indexName, question, k, doc_id: docId, use_llm: useLlm },
    { timeout: LONG_TIMEOUT_MS }
  );
  return response.data;
}