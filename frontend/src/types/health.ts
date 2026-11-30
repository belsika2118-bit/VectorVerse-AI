export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  environment: string;
  python_version: string;
  database: string;
  server_time: string;
}