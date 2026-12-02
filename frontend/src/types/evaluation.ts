import type { SearchMode } from "./documents";

export interface EvalCase {
  question: string;
  expected_title: string | null;
  expected_contains: string | null;
}

export interface EvalBody {
  provider: string;
  index_name: string;
  cases: EvalCase[];
  modes: SearchMode[];
  k: number;
  alpha: number;
  score_threshold: number | null;
  keyword_language: "english" | "simple";
  rerank: boolean;
}

export interface ModeSummary {
  mode: SearchMode;
  answerable: number;
  hits: number;
  hit_rate: number | null;
  hit_ci_low: number | null;
  hit_ci_high: number | null;
  mrr: number | null;
  unanswerable: number;
  abstained: number;
  abstain_rate: number | null;
  mean_ms: number;
}

export interface CaseModeResult {
  first_relevant_rank: number | null;
  returned: number;
  top_title: string | null;
}

export interface CaseResult {
  question: string;
  answerable: boolean;
  expected_title: string | null;
  expected_contains: string | null;
  results: Record<string, CaseModeResult>;
}

export interface EvalResponse {
  k: number;
  reranked: boolean;
  score_threshold: number | null;
  summaries: ModeSummary[];
  cases: CaseResult[];
  warnings: string[];
}