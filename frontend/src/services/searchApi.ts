import type { AdvancedSearchBody, AdvancedSearchResponse } from "../types/documents";
import { api } from "./api";

// The first reranking call may download a model, so allow plenty of time.
const LONG_TIMEOUT_MS = 180_000;

export async function advancedSearch(body: AdvancedSearchBody): Promise<AdvancedSearchResponse> {
  const response = await api.post<AdvancedSearchResponse>("/search/advanced", body, {
    timeout: LONG_TIMEOUT_MS,
  });
  return response.data;
}