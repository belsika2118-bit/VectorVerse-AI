export type ChunkStrategy = "fixed" | "paragraph";

export interface IndexTarget {
  provider: string;
  index_name: string;
  chunks: number;
}

export interface DocumentItem {
  id: number;
  title: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  text_chars: number;
  chunk_strategy: ChunkStrategy;
  chunk_size: number;
  chunk_overlap: number;
  chunk_count: number;
  created_at: string;
  indexed_in: IndexTarget[];
}

export interface ChunkItem {
  id: number;
  chunk_index: number;
  text: string;
  char_start: number;
  char_end: number;
  word_count: number;
}

export interface ChunkListResponse {
  total: number;
  offset: number;
  items: ChunkItem[];
}

export interface ChunkPreviewResponse {
  total_chunks: number;
  shown: number;
  average_chars: number;
  chunks: {
    index: number;
    text: string;
    char_start: number;
    char_end: number;
    word_count: number;
  }[];
}

export interface IndexDocumentResponse {
  indexed: number;
  skipped: number;
  total_chunks: number;
  model_id: string;
  embed_ms: number;
  index_ms: number;
}

export interface DeleteDocumentResponse {
  deleted_chunks: number;
  vectors_removed: number;
  cleanup_failures: string[];
}

export interface DocSearchHit {
  rank: number;
  score: number;
  text: string;
  document_id: number | null;
  document_title: string | null;
  chunk_id: number | null;
  chunk_index: number | null;
  char_start: number | null;
  char_end: number | null;
  orphan: boolean;
  vector_record_id: string;
}

export interface DocSearchResponse {
  query: string;
  metric: string;
  higher_is_better: boolean;
  approximate: boolean;
  hits: DocSearchHit[];
  embed_ms: number;
  search_ms: number;
  db_ms: number;
}