import type {
  ChunkListResponse,
  ChunkPreviewResponse,
  ChunkStrategy,
  DeleteDocumentResponse,
  DocSearchResponse,
  DocumentItem,
  IndexDocumentResponse,
} from "../types/documents";
import { api } from "./api";

// Indexing embeds every chunk, and the first call may load a model.
const LONG_TIMEOUT_MS = 180_000;

export async function listDocuments(signal?: AbortSignal): Promise<DocumentItem[]> {
  return (await api.get<DocumentItem[]>("/documents", { signal })).data;
}

export async function uploadDocument(
  file: File,
  title: string,
  strategy: ChunkStrategy,
  size: number,
  overlap: number
): Promise<DocumentItem> {
  const form = new FormData();
  form.append("file", file);
  form.append("title", title);
  form.append("chunk_strategy", strategy);
  form.append("chunk_size", String(size));
  form.append("chunk_overlap", String(overlap));
  const response = await api.post<DocumentItem>("/documents", form, {
    timeout: LONG_TIMEOUT_MS,
    headers: { "Content-Type": "multipart/form-data" },
  });
  return response.data;
}

export async function listChunks(
  id: number,
  offset: number,
  limit: number,
  signal?: AbortSignal
): Promise<ChunkListResponse> {
  const response = await api.get<ChunkListResponse>(`/documents/${id}/chunks`, {
    params: { offset, limit },
    signal,
  });
  return response.data;
}

export async function previewChunks(
  text: string,
  strategy: ChunkStrategy,
  size: number,
  overlap: number
): Promise<ChunkPreviewResponse> {
  const response = await api.post<ChunkPreviewResponse>("/documents/chunk-preview", {
    text,
    chunk_strategy: strategy,
    chunk_size: size,
    chunk_overlap: overlap,
  });
  return response.data;
}

export async function indexDocument(
  id: number,
  provider: string,
  indexName: string
): Promise<IndexDocumentResponse> {
  const response = await api.post<IndexDocumentResponse>(
    `/documents/${id}/index`,
    { provider, index_name: indexName },
    { timeout: LONG_TIMEOUT_MS }
  );
  return response.data;
}

export async function unindexDocument(
  id: number,
  provider: string,
  indexName: string
): Promise<{ removed: number }> {
  const response = await api.post<{ removed: number }>(`/documents/${id}/unindex`, {
    provider,
    index_name: indexName,
  });
  return response.data;
}

export async function deleteDocument(id: number): Promise<DeleteDocumentResponse> {
  return (await api.delete<DeleteDocumentResponse>(`/documents/${id}`)).data;
}

/** Used by the Semantic Search page in Phase 12. */
export async function searchDocuments(
  provider: string,
  indexName: string,
  query: string,
  k: number,
  where: Record<string, string | number | boolean> = {}
): Promise<DocSearchResponse> {
  const response = await api.post<DocSearchResponse>(
    "/documents/search",
    { provider, index_name: indexName, query, k, where },
    { timeout: LONG_TIMEOUT_MS }
  );
  return response.data;
}