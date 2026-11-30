import axios from "axios";
import type { HealthResponse } from "../types/health";

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api",
  timeout: 10000,
});

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await api.get<HealthResponse>("/health", { signal });
  return response.data;
}