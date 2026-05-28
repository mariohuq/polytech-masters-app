import type { TuningGridState } from "../lib/tuningGrid";

const API_BASE = import.meta.env.VITE_API_BASE ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...init?.headers,
    },
  });
  if (!res.ok) {
    const body = await res.text();
    let detail = body;
    try {
      const j = JSON.parse(body) as { detail?: unknown };
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* keep */
    }
    throw new Error(detail || res.statusText);
  }
  return res.json() as Promise<T>;
}

export type SensorIn = { id_str: string; low: number; high: number };

export type LoopSummary = {
  id: number;
  ui_name: string;
  source_uri: string;
  alert_uri: string;
  sensors: { id_str: string; ui_name: string; low: number | null; high: number | null }[];
  current_model: { id: number; ui_name: string; model_class: string } | null;
  urls?: { alerts_ws?: string; detail?: string };
};

export type LoopDetail = LoopSummary & {
  source_params: Record<string, unknown>;
  infer_config: Record<string, unknown>;
  models: {
    id: number;
    ui_name: string;
    model_class: string;
    hyperparameters: Record<string, unknown>;
    is_current: boolean;
  }[];
  urls: {
    source_ws: string;
    alerts_ws: string;
    grafana_template: string;
  };
};

export const api = {
  health: () => request<{ status: string }>("/health"),
  readiness: () => request<{ status: string; models: string[] }>("/readiness"),

  listLoops: () => request<{ loops: LoopSummary[] }>("/api/loops"),
  defaultSourceUri: (seed: number, sensors: SensorIn[]) =>
    request<{ source_uri: string }>(
      `/api/loops/default-source-uri?seed=${seed}&sensors=${encodeURIComponent(JSON.stringify(sensors))}`,
    ),
  getLoop: (id: number) => request<LoopDetail>(`/api/loops/${id}`),
  createLoop: (body: {
    ui_name: string;
    seed: number;
    sensors: SensorIn[];
    source_uri?: string;
    infer_config?: {
      buffer?: { window_size?: number; stride?: number };
      filters?: Record<string, unknown>;
    };
  }) => request<LoopDetail>("/api/loops", { method: "POST", body: JSON.stringify(body) }),
  deleteLoop: (id: number) =>
    request<{ status: string }>(`/api/loops/${id}`, { method: "DELETE" }),

  addModel: (
    loopId: number,
    body: {
      ui_name: string;
      hyperparameters: Record<string, unknown>;
      copy_from_model_id?: number;
    },
  ) =>
    request<{ id: number }>(`/api/loops/${loopId}/models`, {
      method: "POST",
      body: JSON.stringify({ model_class: "composite", ...body }),
    }),
  deleteModel: (loopId: number, modelId: number) =>
    request(`/api/loops/${loopId}/models/${modelId}`, { method: "DELETE" }),
  setCurrentModel: (loopId: number, modelId: number) =>
    request(`/api/loops/${loopId}/models/current`, {
      method: "PUT",
      body: JSON.stringify({ model_id: modelId }),
    }),
  listAnomalies: (loopId: number, hours = 24, limit = 50) =>
    request<{
      anomalies: { id: number; sensor_id: string; kind: string; timestamp: string }[];
    }>(`/api/loops/${loopId}/anomalies?hours=${hours}&limit=${limit}`),

  modelTemplate: () =>
    request<{ model_class: string; hyperparameters: Record<string, unknown> }>(
      "/api/loops/meta/model-template",
    ),

  getTuningGrid: (loopId: number) =>
    request<TuningGridState & { loop_id: number }>(`/api/loops/${loopId}/tuning-grid`),

  saveTuningGrid: (loopId: number, ranges: Record<string, { min: number; max: number; points: number }>) =>
    request<TuningGridState & { loop_id: number }>(
      `/api/loops/${loopId}/tuning-grid`,
      { method: "PUT", body: JSON.stringify({ ranges }) },
    ),

  trainSynthetic: (
    loopId: number,
    body?: {
      n_steps?: number;
      match_window?: number;
      persist?: boolean;
      ui_name?: string;
      set_current?: boolean;
      search_method?: "grid" | "random";
      n_trials?: number;
      tuning_seed?: number;
    },
  ) =>
    request<{
      created_model?: { id: number; ui_name: string };
      best_hyperparameters?: Record<string, unknown>;
    }>(`/api/loops/${loopId}/train-synthetic`, {
      method: "POST",
      body: JSON.stringify(body ?? { persist: true }),
    }),

  mockProfile: (seed: number) =>
    request<Record<string, unknown>>(`/mock/profile?seed=${seed}`),
};

export type StreamEvent = {
  phase: string;
  seed?: number;
  model?: string;
  generator?: Record<string, unknown>;
  t?: number;
  n_rows?: number;
  x?: number[];
  proba?: number[];
  predict?: number[];
};

export function streamUrl(seed: number): string {
  return `${API_BASE}/mock/stream?seed=${seed}`;
}

export function grafanaTemplateUrl(loopId: number): string {
  return `${API_BASE}/api/loops/${loopId}/grafana-template`;
}
