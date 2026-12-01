export interface IndexExperimentRequest {
  n_vectors: number;
  dimension: number;
  n_queries: number;
  n_clusters: number;
  k: number;
  metric: "cosine" | "euclidean" | "dot";
  seed: number;
  repeats: number;
  include_hnsw: boolean;
  hnsw_m: number;
  hnsw_ef_construction: number;
  hnsw_ef_search: number[];
  include_ivf: boolean;
  ivf_nlist: number;
  ivf_nprobe: number[];
}

export interface ExperimentEntry {
  id: string;
  family: "flat" | "hnsw" | "ivf";
  label: string;
  params: Record<string, number>;
  build_ms: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  qps: number;
  recall_at_k: number;
  serialized_mb: number;
}

export interface IndexExperimentResponse {
  dataset: Record<string, string | number>;
  results: ExperimentEntry[];
  insights: string[];
  warnings: string[];
  hardware: Record<string, string | number | null>;
  total_ms: number;
}