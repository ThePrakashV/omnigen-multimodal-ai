import { ApiError } from "@/lib/api";

// One place that turns an error into text. A 401 means the login expired.
export function errorText(err: unknown, onAuthExpired: () => void): string {
  if (err instanceof ApiError) {
    if (err.status === 401) {
      onAuthExpired();
    }
    return err.message;
  }
  if (err instanceof DOMException && err.name === "AbortError") {
    return "";
  }
  return err instanceof Error ? err.message : "Edho thappu aagiduchu. Thirumba try pannu.";
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}