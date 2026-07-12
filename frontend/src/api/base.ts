import axios, { AxiosError, type AxiosRequestConfig } from "axios";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "";

export class ApiError extends Error {
  status: number;
  payload: unknown;

  constructor(status: number, message: string, payload: unknown) {
    super(message);
    this.status = status;
    this.payload = payload;
  }
}

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60_000,
});

function formatApiDetail(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail.trim()) return detail;
  if (Array.isArray(detail)) {
    const messages = detail.map((item) => {
      if (!item || typeof item !== "object") return String(item);
      const record = item as Record<string, unknown>;
      const location = Array.isArray(record.loc) ? record.loc.join(".") : "request";
      return `${location}: ${String(record.msg ?? "invalid value")}`;
    });
    return messages.join("; ");
  }
  if (detail && typeof detail === "object") {
    const record = detail as Record<string, unknown>;
    if (typeof record.error === "string") return record.error;
    try {
      return JSON.stringify(detail);
    } catch {
      return fallback;
    }
  }
  return fallback;
}

export async function request<T>(
  path: string,
  init: (RequestInit & { json?: unknown }) | AxiosRequestConfig = {},
): Promise<T> {
  const { json, method, headers, body, ...rest } = init as RequestInit & {
    json?: unknown;
  };

  try {
    const response = await apiClient.request<T>({
      url: path,
      method: method ?? "GET",
      headers: headers as AxiosRequestConfig["headers"],
      data: json ?? body,
      ...(rest as AxiosRequestConfig),
    });
    return response.data;
  } catch (error) {
    if (error instanceof AxiosError) {
      const status = error.response?.status ?? 0;
      const payload = error.response?.data ?? null;
      const detailValue =
        payload && typeof payload === "object" && "detail" in payload
          ? (payload as Record<string, unknown>).detail
          : null;
      const detail = formatApiDetail(detailValue, error.message);
      throw new ApiError(status, detail, payload);
    }
    throw error;
  }
}

export function resolveImageUrl(imageUrl: string | null | undefined): string | undefined {
  if (!imageUrl) return undefined;
  if (imageUrl.startsWith("http://") || imageUrl.startsWith("https://")) return imageUrl;
  if (imageUrl.startsWith("/uploads/") || imageUrl.startsWith("/data/")) {
    return `${API_BASE_URL}${imageUrl}`;
  }
  return imageUrl;
}
