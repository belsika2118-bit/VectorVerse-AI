export interface VectorStoreCapabilities {
  is_database: boolean;
  summary: string;
  metadata_filtering: boolean;
  supports_rebuild: boolean;
  supports_search_params: boolean;
  persistence: string;
  index_types: IndexTypeInfo[];
  limitations: string[];
}

/** Kept so Phase 7 imports keep working. */
export type FaissCapabilities = VectorStoreCapabilities;