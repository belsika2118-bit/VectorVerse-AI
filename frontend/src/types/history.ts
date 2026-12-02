export interface RunItem {
  id: number;
  module: string;
  name: string;
  duration_ms: number | null;
  created_at: string | null;
  parameters: unknown;
  result: unknown;
  metrics: Record<string, number>;
}

export interface DiffRow {
  key: string;
  a: unknown;
  b: unknown;
  only_in: "a" | "b" | null;
}

export interface CompareResponse {
  a: RunItem;
  b: RunItem;
  same_module: boolean;
  parameter_diff: DiffRow[];
  result_diff: DiffRow[];
}

export interface ModulesResponse {
  modules: { module: string; count: number }[];
  capabilities: { has_time: boolean; has_parameters: boolean; has_result: boolean };
}