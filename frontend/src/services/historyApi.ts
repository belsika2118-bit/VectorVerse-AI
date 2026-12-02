import type { CompareResponse, ModulesResponse, RunItem } from "../types/history";
import { api } from "./api";

export async function fetchModules(signal?: AbortSignal): Promise<ModulesResponse> {
  return (await api.get<ModulesResponse>("/history/modules", { signal })).data;
}

export async function fetchRuns(
  module: string, limit: number, offset: number, signal?: AbortSignal
): Promise<{ items: RunItem[]; total: number }> {
  const params: Record<string, string | number> = { limit, offset };
  if (module) params.module = module;
  return (await api.get("/history/runs", { params, signal })).data;
}

export async function compareRuns(a: number, b: number): Promise<CompareResponse> {
  return (await api.get<CompareResponse>("/history/compare", { params: { a, b } })).data;
}

export async function deleteRun(id: number): Promise<void> {
  await api.delete(`/history/runs/${id}`);
}

export async function deleteOlderThan(days: number): Promise<number> {
  return (await api.post<{ removed: number }>("/history/delete-older", null, { params: { days } })).data.removed;
}