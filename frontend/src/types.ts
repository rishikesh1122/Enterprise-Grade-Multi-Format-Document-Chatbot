export type DocumentFormat = "pdf" | "docx" | "xlsx";
export type DocumentStatus = "pending" | "processing" | "completed" | "failed";
export type LLMTier = "auto" | "gpt" | "claude" | "llama";

export interface DocumentInfo {
  document_id: string;
  filename: string;
  format: DocumentFormat;
  status: DocumentStatus;
  chunk_count: number;
  created_at: string;
  error?: string | null;
}

export interface DocumentListResponse {
  documents: DocumentInfo[];
  total: number;
}

export interface DocumentUploadResponse {
  document_id: string;
  filename: string;
  format: DocumentFormat;
  status: DocumentStatus;
  message: string;
}

export interface SourceChunk {
  document_id: string;
  chunk_id: string;
  content: string;
  score: number;
  metadata: Record<string, unknown>;
}

export interface ChatRequest {
  query: string;
  document_ids?: string[] | null;
  llm_tier?: LLMTier;
  top_k?: number;
  use_cache?: boolean;
}

export interface ChatResponse {
  answer: string;
  sources: SourceChunk[];
  llm_model: string;
  latency_ms: number;
  cached: boolean;
}

export interface MetricsResponse {
  precision_at_k: number | null;
  recall: number | null;
  avg_latency_ms: number;
  total_queries: number;
  total_documents: number;
  cache_hit_rate: number;
  estimated_cost_usd: number;
}

export interface HealthResponse {
  status: string;
  version: string;
  services: Record<string, string>;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceChunk[];
  model?: string;
  latency_ms?: number;
  cached?: boolean;
  timestamp: Date;
}
