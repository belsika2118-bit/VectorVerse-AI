export async function getChunkContext(
  chunkId: number,
  before = 1,
  after = 1
): Promise<ChunkContextResponse> {
  const response = await api.get<ChunkContextResponse>(`/documents/chunks/${chunkId}/context`, {
    params: { before, after },
  });
  return response.data;
}