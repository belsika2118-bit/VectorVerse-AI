export interface SearchTarget {
  provider: string;
  index_name: string;
  chunks: number;
  documents: number;
  model_id: string;
}

export interface ChunkContext {
  document_id: number;
  document_title: string;
  total_chunks: number;
  chunks: {
    id: number;
    chunk_index: number;
    text: string;
    char_start: number;
    char_end: number;
    is_target: boolean;
  }[];
}