import axios from "axios";
import type {
  CompareResponse,
  EmbedResponse,
  ModelListResponse,
} from "../types/embeddings";
import type { HealthResponse } from "../types/health";
import type {
  MetricId,
  MetricListResponse,
  NumericSimilarityResponse,
  SimilaritySearchResponse,
} from "../types/similarity";
import type {
  ExperimentSummary,
  VectorOperation,
  VectorOperationResponse,
} from "../types/vectors";

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api",
  timeout: 10000,
});

// Loading (or first downloading) an embedding model can take minutes.
const MODEL_TIMEOUT_MS = 180_000;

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

export async function fetchEmbeddingModels(
  signal?: AbortSignal
): Promise<ModelListResponse> {
  const response = await api.get<ModelListResponse>("/embeddings/models", { signal });
  return response.data;
}

export async function generateEmbeddings(
  texts: string[],
  modelId: string,
  signal?: AbortSignal
): Promise<EmbedResponse> {
  const response = await api.post<EmbedResponse>(
    "/embeddings/generate",
    { texts, model_id: modelId || null },
    { signal, timeout: MODEL_TIMEOUT_MS }
  );
  return response.data;
}

export async function compareSentences(
  texts: string[],
  modelId: string,
  signal?: AbortSignal
): Promise<CompareResponse> {
  const response = await api.post<CompareResponse>(
    "/embeddings/compare",
    { texts, model_id: modelId || null },
    { signal, timeout: MODEL_TIMEOUT_MS }
  );
  return response.data;
}

export async function fetchSimilarityMetrics(
  signal?: AbortSignal
): Promise<MetricListResponse> {
  const response = await api.get<MetricListResponse>("/similarity/metrics", { signal });
  return response.data;
}

export interface SimilaritySearchParams {
  query: string;
  candidates: string[];
  metric: MetricId;
  modelId: string;
  normalize: boolean;
}

export async function runSimilaritySearch(
  params: SimilaritySearchParams,
  signal?: AbortSignal
): Promise<SimilaritySearchResponse> {
  const response = await api.post<SimilaritySearchResponse>(
    "/similarity/search",
    {
      query: params.query,
      candidates: params.candidates,
      metric: params.metric,
      model_id: params.modelId || null,
      normalize: params.normalize,
    },
    { signal, timeout: MODEL_TIMEOUT_MS }
  );
  return response.data;
}

export async function runNumericSimilarity(
  a: number[],
  b: number[],
  signal?: AbortSignal
): Promise<NumericSimilarityResponse> {
  const response = await api.post<NumericSimilarityResponse>(
    "/similarity/vectors",
    { a, b },
    { signal }
  );
  return response.data;
}