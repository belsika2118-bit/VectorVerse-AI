import type { MetricId } from "./similarity";

export type IndexType = "flat" | "hnsw" | "ivf";

export interface ParamSpec {
  key: string;
  label: string;
  min: number;
  max: number;
  default: number;
  stage: "build" | "search";
  help: string;
}

export interface IndexTypeInfo {
  id: IndexType;
  label: string;
  summary: string;
  approximate: boolean;
  requires_training: boolean;
  metrics: MetricId[];
  params: ParamSpec[];
  delete_note: string;
}

export interface FaissCapabilities {
  is_database: boolean;
  summary: string;
  metadata_filtering: boolean;
  persistence: string;
  index_types: IndexTypeInfo[];
  limitations: string[];
}

export interface ProviderInfo {
  provider: string;
  label: string;
  kind: string;
  integrated: boolean;
  optional: boolean;
  phase: number;
  summary: string;
  status: string;
  version: string | null;
  capabilities: FaissCapabilities | null;
}

export interface IndexInfo {
  name: string;
  provider: string;
  model_id: string;
  dimension: number;
  metric: MetricId;
  index_type: IndexType;
  params: Record<string, number>;
  count: number;
  is_trained: boolean;
  approximate: boolean;
  higher_is_better: boolean;
  created_at: string;
  vector_bytes: number;
  notes: string[];
}

export interface CreateIndexBody {
  name: string;
  model_id: string | null;
  metric: MetricId;
  index_type: IndexType;
  params: Record<string, number>;
}

export interface AddRecordsResponse {
  added_ids: string[];
  count: number;
  dimension: number;
  embed_ms: number;
  index_ms: number;
}

export interface SearchHit {
  rank: number;
  record_id: string;
  score: number;
  text: string;
  metadata: Record<string, string | number | boolean>;
}

export interface SearchResponse {
  query: string;
  metric: MetricId;
  higher_is_better: boolean;
  approximate: boolean;
  params_used: Record<string, number>;
  hits: SearchHit[];
  embed_ms: number;
  search_ms: number;
}

export interface RecordItem {
  id: string;
  text: string;
  metadata: Record<string, string | number | boolean>;
  vector_preview: number[];
}

export interface RecordListResponse {
  total: number;
  offset: number;
  items: RecordItem[];
}

export interface DeleteRecordsResponse {
  deleted: number;
  missing: string[];
  count: number;
}