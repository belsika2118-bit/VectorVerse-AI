export type MetricId = "cosine" | "euclidean" | "dot" | "manhattan";

export interface MetricInfo {
  id: MetricId;
  label: string;
  kind: "similarity" | "distance";
  higher_is_better: boolean;
  value_range: string;
  formula: string;
  explanation: string;
  caveat: string;
}

export interface MetricListResponse {
  metrics: MetricInfo[];
}

export interface CandidateResult {
  index: number;
  text: string;
  rank: number | null;
  scores: Record<MetricId, number | null>;
  ranks: Record<MetricId, number | null>;
}

export interface SimilaritySearchResponse {
  model_id: string;
  dimension: number;
  metric: MetricId;
  kind: "similarity" | "distance";
  higher_is_better: boolean;
  query: string;
  normalized: boolean;
  results: CandidateResult[];
  notes: string[];
  encode_ms: number;
}

export interface NumericSimilarityResponse {
  dimensions: number;
  scores: Record<MetricId, number | null>;
  steps: Record<string, string[]>;
  notes: string[];
}