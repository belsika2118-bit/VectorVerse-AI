export interface RagStatus {
  configured: boolean;
  model: string;
}

export interface RagSource {
  n: number;
  document_id: number;
  document_title: string;
  chunk_id: number;
  chunk_index: number;
  char_start: number;
  char_end: number;
  score: number;
  text: string;
}

export interface RagAnswer {
  question: string;
  mode: "answer" | "retrieve_only";
  note: string | null;
  answer: string | null;
  cited: number[];
  sources: RagSource[];
  system_prompt: string;
  user_prompt: string;
  model: string | null;
  input_tokens: number | null;
  output_tokens: number | null;
  retrieval_ms: number;
  llm_ms: number | null;
}