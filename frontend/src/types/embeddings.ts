export interface ModelInfo {
  model_id: string;
  label: string;
  description: string;
  approx_size_mb: number;
  languages: string;
  loaded: boolean;
  dimension: number | null;
}

export interface ModelListResponse {
  default_model_id: string;
  models: ModelInfo[];
}

export interface EmbeddingItem {
  text: string;
  dimension: number;
  token_count: number;
  truncated: boolean;
  norm: number;
  values: number[];
}

export interface EmbedResponse {
  model_id: string;
  dimension: number;
  max_seq_length: number | null;
  items: EmbeddingItem[];
  model_load_ms: number;
  encode_ms: number;
}

export interface PairScore {
  a_index: number;
  b_index: number;
  cosine: number;
}

export interface CompareResponse {
  model_id: string;
  dimension: number;
  texts: string[];
  matrix: number[][];
  pairs: PairScore[];
  encode_ms: number;
}