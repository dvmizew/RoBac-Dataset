import type {
  AskResponse,
  BacItem,
  GradeResponse,
  HealthResponse,
  ItemsResponse,
  SearchResponse,
  StatsResponse,
} from "./types";

const API_BASE =
  (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/+$/, "") ||
  "http://127.0.0.1:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {};
  if (init?.body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { ...headers, ...(init?.headers as Record<string, string> | undefined) },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

export function fetchStats(): Promise<StatsResponse> {
  return request<StatsResponse>("/stats");
}

export interface ItemFilters {
  subject?: string;
  year?: number;
  session?: string;
  has_rubric?: boolean;
  q?: string;
  limit?: number;
  offset?: number;
}

function buildItemParams(filters: ItemFilters): string {
  const params = new URLSearchParams();
  if (filters.subject) params.set("subject", filters.subject);
  if (filters.year !== undefined) params.set("year", String(filters.year));
  if (filters.session) params.set("session", filters.session);
  if (filters.has_rubric !== undefined) {
    params.set("has_rubric", String(filters.has_rubric));
  }
  if (filters.q) params.set("q", filters.q);
  if (filters.limit !== undefined) params.set("limit", String(filters.limit));
  if (filters.offset !== undefined) params.set("offset", String(filters.offset));
  return params.toString();
}

export function fetchItems(filters: ItemFilters): Promise<ItemsResponse> {
  const qs = buildItemParams(filters);
  return request<ItemsResponse>(`/items${qs ? `?${qs}` : ""}`);
}

export function fetchRandomItem(
  filters: Omit<ItemFilters, "limit" | "offset">
): Promise<BacItem> {
  const qs = buildItemParams(filters);
  return request<BacItem>(`/items/random${qs ? `?${qs}` : ""}`);
}

export function searchItems(payload: {
  query: string;
  top_k?: number;
  subject?: string;
  year?: number;
  session?: string;
  has_rubric?: boolean;
}): Promise<SearchResponse> {
  return request<SearchResponse>("/search", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function askQuestion(payload: {
  question: string;
  top_k?: number;
  subject?: string;
  year?: number;
  session?: string;
  has_rubric?: boolean;
}): Promise<AskResponse> {
  return request<AskResponse>("/ask", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export interface AskStreamHandlers {
  onSources: (data: Pick<AskResponse, "citations" | "sources" | "provider" | "mode">) => void;
  onThinking: (delta: string) => void;
  onAnswer: (delta: string) => void;
  onDone: (data: Pick<AskResponse, "mode" | "provider">) => void;
}

export async function askQuestionStream(
  payload: {
    question: string;
    top_k?: number;
    subject?: string;
    year?: number;
    session?: string;
    has_rubric?: boolean;
  },
  handlers: AskStreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${API_BASE}/ask/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok || !res.body) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatchFrame = (frame: string) => {
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of frame.split("\n")) {
      if (line.startsWith("event:")) eventName = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (!dataLines.length) return;
    const data = JSON.parse(dataLines.join("\n"));
    if (eventName === "sources") handlers.onSources(data);
    else if (eventName === "thinking") handlers.onThinking(String(data.delta ?? ""));
    else if (eventName === "answer") handlers.onAnswer(String(data.delta ?? ""));
    else if (eventName === "done") handlers.onDone(data);
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, idx).replace(/\r/g, "");
      buffer = buffer.slice(idx + 2);
      if (frame.trim()) dispatchFrame(frame);
    }
  }
  if (buffer.trim()) dispatchFrame(buffer.replace(/\r/g, ""));
}

export function gradeAnswer(payload: {
  item_id: string;
  student_answer: string;
}): Promise<GradeResponse> {
  return request<GradeResponse>("/grade", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
