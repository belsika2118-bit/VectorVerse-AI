import axios from "axios";

/** Convert any error into a short message safe to show the user. */
export function getErrorMessage(err: unknown): string {
  if (axios.isAxiosError(err)) {
    if (err.code === "ECONNABORTED") {
      return "The request timed out. The first run of a model downloads it, so try again in a moment.";
    }
    if (!err.response) {
      return "Cannot reach the backend. Is Uvicorn running on port 8000?";
    }
    const detail = err.response.data?.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((item: { msg?: string }) => item.msg ?? "Invalid input")
        .join("; ");
    }
    return "The backend returned an error.";
  }
  return "Something went wrong.";
}