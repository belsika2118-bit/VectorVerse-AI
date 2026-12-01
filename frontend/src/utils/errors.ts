import axios from "axios";

export function getErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const data: unknown = error.response?.data;
    if (typeof data === "object" && data !== null && "detail" in data) {
      const detail = data.detail;
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) {
        const messages = detail
          .map((item) => {
            if (typeof item === "object" && item !== null && "msg" in item) {
              return typeof item.msg === "string" ? item.msg : null;
            }
            return null;
          })
          .filter((message): message is string => message !== null);
        if (messages.length > 0) return messages.join("; ");
      }
    }
    return error.message || "The request failed.";
  }

  if (error instanceof Error) return error.message;
  return "An unexpected error occurred.";
}
