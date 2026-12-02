import { api } from "./api";

export interface ReportResponse {
  markdown: string;
  included: number;
  missing_ids: number[];
}

export async function buildReport(body: { title: string; notes: string; run_ids: number[] }): Promise<ReportResponse> {
  return (await api.post<ReportResponse>("/report/preview", body)).data;
}