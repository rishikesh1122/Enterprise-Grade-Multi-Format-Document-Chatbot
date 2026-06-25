import type {
  ChatRequest,
  ChatResponse,
  DocumentInfo,
  DocumentListResponse,
  DocumentUploadResponse,
  HealthResponse,
  MetricsResponse,
} from "../types";

const API_BASE = "/api/v1";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, options);
  if (!response.ok) {
    const body = await response.text();
    let message = `Request failed (${response.status})`;
    try {
      const json = JSON.parse(body);
      message = json.detail ?? json.message ?? message;
    } catch {
      if (body) message = body;
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export const api = {
  health: () => request<HealthResponse>("/health"),

  listDocuments: () => request<DocumentListResponse>("/documents"),

  getDocument: (id: string) => request<DocumentInfo>(`/documents/${id}`),

  getDocumentStatus: (id: string) =>
    request<{ document_id: string; status: string; progress: number; message: string }>(
      `/documents/${id}/status`,
    ),

  uploadDocument: async (file: File): Promise<DocumentUploadResponse> => {
    const form = new FormData();
    form.append("file", file);
    return request<DocumentUploadResponse>("/documents/upload", {
      method: "POST",
      body: form,
    });
  },

  deleteDocument: (id: string) =>
    request<{ message: string; document_id: string }>(`/documents/${id}`, {
      method: "DELETE",
    }),

  chat: (payload: ChatRequest) =>
    request<ChatResponse>("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  metrics: () => request<MetricsResponse>("/metrics"),
};
