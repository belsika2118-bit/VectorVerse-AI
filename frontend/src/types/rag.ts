import type { AdvancedSearchBody } from "./documents";

export type RagBody = AdvancedSearchBody & { max_context_chars: number };

export interface RagSource {
  n: number;
  document_id: number | null;
  document_title: string;
  chunk_index: number | null;
  text: string;
  cited: boolean;
}

export interface RagResponse {
  question: string;
  answer: string | null;
  no_answer_reason: string | null;
  sources: RagSource[];
  cited: number[];
  invalid_citations: number[];
  retrieved: number;
  used_in_prompt: number;
  llm_model: string | null;
  retrieval_ms: number;
  llm_ms: number;
  warnings: string[];
}

export interface LlmStatus {
  configured: boolean;
  provider: string;
  model: string | null;
  local: boolean;
}