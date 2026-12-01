export async function searchIndex(
  provider: string,
  name: string,
  query: string,
  k: number,
  searchParams: Record<string, number>,
  where: Record<string, string> = {}
): Promise<SearchResponse> {
  const response = await api.post<SearchResponse>(
    `${base(provider)}/${encodeURIComponent(name)}/search`,
    { query, k, search_params: searchParams, where },
    { timeout: LONG_TIMEOUT_MS }
  );
  return response.data;
}