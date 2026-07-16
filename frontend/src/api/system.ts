import type { ServiceControlAction, ServiceControlResult, SystemOverview, SystemStatus } from "../types/system";
import { request } from "./base";

export const systemApi = {
  status: (refresh = true) =>
    request<SystemStatus>(`/api/system/status?refresh=${refresh}`, { timeout: 5_000 }),
  overview: () => request<SystemOverview>("/api/system/overview", { timeout: 3_000 }),
  control: (service: "redis" | "celery" | "ollama", action: ServiceControlAction) =>
    request<ServiceControlResult>(`/api/system/services/${service}/${action}`, {
      method: "POST",
      timeout: 120_000,
    }),
};
