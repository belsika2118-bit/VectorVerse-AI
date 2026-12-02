export type SearchMode = "vector" | "keyword" | "hybrid";

export interface AdvancedHit {
  rank: number;
  text: string;
  orphan: boolean;
  document_id: number | null;
  document_title: string | null;
  chunk_id: number | null;
  chunk_index: number | null;
  char_start: number | null;
  char_end: number | null;
  vector_record_id: string | null;
  vector_rank: number | null;
  vector_score: number | null;
  keyword_rank: number | null;
  keyword_score: number | null;
  fused_score: number | null;
  rerank_score: number | null;
  rank_before_rerank: number | null;
}

export interface AdvancedSearchBody {
  provider: string;
  index_name: string;
  query: string;
  mode: SearchMode;
  k: number;
  alpha: number;
  score_threshold: number | null;
  doc_ids: number[];
  keyword_language: "english" | "simple";
  rerank: boolean;
}

export interface AdvancedSearchResponse {
  query: string;
  mode: SearchMode;
  metric: string | null;
  higher_is_better: boolean | null;
  approximate: boolean | null;
  keyword_engine: string | null;
  filter_mode: "none" | "pre" | "post";
  threshold_rule: string | null;
  vector_candidates: number;
  vector_dropped_by_threshold: number;
  filtered_out: number;
  keyword_candidates: number;
  vector_scores: number[];
  reranked: boolean;
  reranker_model: string | null;
  hits: AdvancedHit[];
  timings: {
    embed_ms: number;
    vector_ms: number;
    keyword_ms: number;
    db_ms: number;
    rerank_ms: number;
  };
  warnings: string[];
}