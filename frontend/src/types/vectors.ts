export type VectorOperation =
  | "info"
  | "magnitude"
  | "normalize"
  | "add"
  | "subtract"
  | "dot";

export interface VectorOperationResponse {
  operation: VectorOperation;
  result: number | number[];
  steps: string[];
  explanation: string;
  dimensions: number;
}

export interface ExperimentItem {
  id: number;
  module: string;
  name: string;
  duration_ms: number | null;
  created_at: string;
}

export interface ExperimentSummary {
  total: number;
  by_module: Record<string, number>;
  recent: ExperimentItem[];
}