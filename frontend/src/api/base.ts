import axios, { type AxiosRequestConfig } from "axios";

export const API_BASE_URL = String(import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

export function apiKeyHeader(): Record<string, string> {
  const configured = import.meta.env.DEV ? String(import.meta.env.VITE_DEV_API_KEY ?? "").trim() : "";
  const stored = typeof window === "undefined" ? "" : String(window.localStorage.getItem("gdsagent.apiKey") ?? "").trim();
  const key = stored || configured;
  return key ? { "X-API-Key": key } : {};
}

export class ApiError extends Error {
  readonly status: number;
  readonly payload: unknown;
  readonly code?: string;

  constructor(status: number, message: string, payload: unknown, code?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.payload = payload;
    this.code = code;
  }
}

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60_000,
  headers: { Accept: "application/json" },
});

apiClient.interceptors.request.use((config) => {
  config.headers.set("X-API-Key", apiKeyHeader()["X-API-Key"] ?? null);
  return config;
});

type RequestOptions = Omit<AxiosRequestConfig, "baseURL" | "data" | "url"> & {
  json?: unknown;
  body?: unknown;
};

const HTTP_STATUS_MESSAGES: Record<number, string> = {
  400: "请求参数不正确",
  401: "登录状态已失效",
  403: "当前操作没有权限",
  404: "请求的资源不存在",
  409: "资源状态冲突，请刷新后重试",
  422: "提交的数据未通过校验",
  429: "请求过于频繁，请稍后重试",
  500: "后端服务发生错误",
  502: "后端服务暂时不可用",
  503: "依赖服务未就绪",
  504: "后端服务响应超时",
};

function detailFromPayload(payload: unknown): unknown {
  if (typeof payload === "string") return payload;
  if (!payload || typeof payload !== "object") return null;

  const record = payload as Record<string, unknown>;
  return record.detail ?? record.error ?? record.message ?? null;
}

function formatApiDetail(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail.trim()) return detail.trim();
  if (Array.isArray(detail)) {
    const messages = detail.map((item) => {
      if (!item || typeof item !== "object") return String(item);
      const record = item as Record<string, unknown>;
      const location = Array.isArray(record.loc) ? record.loc.join(".") : "request";
      return `${location}: ${String(record.msg ?? "invalid value")}`;
    });
    const message = messages.filter(Boolean).join("; ");
    return message || fallback;
  }
  if (detail && typeof detail === "object") {
    const record = detail as Record<string, unknown>;
    for (const key of ["detail", "error", "message", "reason"]) {
      if (typeof record[key] === "string" && record[key].trim()) return record[key].trim();
    }
    try {
      return JSON.stringify(detail);
    } catch {
      return fallback;
    }
  }
  return fallback;
}

export function formatApiErrorText(status: number, text: string): string {
  const trimmed = text.trim();
  const fallback = HTTP_STATUS_MESSAGES[status] ?? (trimmed || "请求失败");
  if (!trimmed) return fallback;
  try {
    const payload = JSON.parse(trimmed);
    return formatApiDetail(detailFromPayload(payload), fallback);
  } catch {
    return trimmed;
  }
}

export async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { json, body, ...config } = options;
  const data = Object.prototype.hasOwnProperty.call(options, "json") ? json : body;

  try {
    const response = await apiClient.request<T>({
      ...config,
      url: path,
      method: config.method ?? "GET",
      data,
    });
    return response.data;
  } catch (error) {
    if (!axios.isAxiosError(error)) throw error;

    const status = error.response?.status ?? 0;
    const payload = error.response?.data ?? null;
    let fallback = HTTP_STATUS_MESSAGES[status] ?? error.message ?? "请求失败";

    if (error.code === "ECONNABORTED" || error.code === "ETIMEDOUT") {
      fallback = "请求超时，请稍后重试";
    } else if (error.code === "ERR_CANCELED") {
      fallback = "请求已取消";
    } else if (!error.response) {
      fallback = "无法连接后端服务，请检查 API 服务是否启动";
    }

    const message = formatApiDetail(detailFromPayload(payload), fallback);
    throw new ApiError(status, message, payload, error.code);
  }
}

export function resolveImageUrl(imageUrl: string | null | undefined): string | undefined {
  if (!imageUrl) return undefined;
  if (/^(?:https?:|data:|blob:)/i.test(imageUrl)) return imageUrl;
  if (imageUrl.startsWith("/uploads/") || imageUrl.startsWith("/data/")) {
    return `${API_BASE_URL}${imageUrl}`;
  }
  return imageUrl;
}
