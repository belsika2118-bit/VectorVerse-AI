export async function listTargets(signal?: AbortSignal): Promise<SearchTarget[]> {
  return (await api.get<SearchTarget[]>("/documents/targets", { signal })).data;
}

export async function getChunkContext(
  chunkId: number,
  before = 1,
  after = 1
): Promise<ChunkContext> {
  const response = await api.get<ChunkContext>(`/documents/chunks/${chunkId}/context`, {
    params: { before, after },
  });
  return response.data;
}