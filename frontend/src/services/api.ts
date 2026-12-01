import axios from "axios";
import type { HealthResponse } from "../types/health";
import type {
  ExperimentSummary,
  VectorOperation,
  VectorOperationResponse,
} from "../types/vectors";

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api",
  timeout: 10000,
});

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await api.get<HealthResponse>("/health", { signal });
  return response.data;
}

const TWO_VECTOR_OPERATIONS: VectorOperation[] = ["add", "subtract", "dot"];

export async function runVectorOperation(
  operation: VectorOperation,
  a: number[],
  b?: number[],
  signal?: AbortSignal
): Promise<VectorOperationResponse> {
  const body = TWO_VECTOR_OPERATIONS.includes(operation) ? { a, b } : { vector: a };
  const response = await api.post<VectorOperationResponse>(`/vectors/${operation}`, body, {
    signal,
  });
  return response.data;
}

export async function fetchExperimentSummary(
  signal?: AbortSignal
): Promise<ExperimentSummary> {
  const response = await api.get<ExperimentSummary>("/experiments/summary", { signal });
  return response.data;
}