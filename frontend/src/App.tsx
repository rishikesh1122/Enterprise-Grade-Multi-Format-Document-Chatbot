import { useCallback, useEffect, useRef, useState } from "react";
import "./App.css";
import { api } from "./api/client";
import { ChatPanel } from "./components/ChatPanel";
import { DocumentList } from "./components/DocumentList";
import { Header } from "./components/Header";
import { MetricsBar } from "./components/MetricsBar";
import { UploadZone } from "./components/UploadZone";
import type { ChatMessage, DocumentInfo, LLMTier } from "./types";

function uid() {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

function sessionKey(selectedIds: Set<string>): string {
  if (selectedIds.size === 0) return "all";
  return Array.from(selectedIds).sort().join("|");
}

export default function App() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [chatSessions, setChatSessions] = useState<Record<string, ChatMessage[]>>({});
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [llmTier, setLlmTier] = useState<LLMTier>("auto");
  const [topK, setTopK] = useState(5);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const skipCacheRef = useRef(false);
  const activeSession = sessionKey(selectedIds);
  const messages = chatSessions[activeSession] ?? [];

  const selectedLabels = documents
    .filter((d) => selectedIds.has(d.document_id))
    .map((d) => d.filename);

  const updateSession = (key: string, updater: (prev: ChatMessage[]) => ChatMessage[]) => {
    setChatSessions((prev) => ({
      ...prev,
      [key]: updater(prev[key] ?? []),
    }));
  };

  const handleNewChat = () => {
    setChatSessions((prev) => {
      const next = { ...prev };
      delete next[activeSession];
      return next;
    });
    skipCacheRef.current = true;
  };

  const loadDocuments = useCallback(async () => {
    try {
      const data = await api.listDocuments();
      setDocuments(data.documents);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load documents");
    }
  }, []);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  // Poll while any document is pending/processing
  useEffect(() => {
    const needsPoll = documents.some(
      (d) => d.status === "pending" || d.status === "processing",
    );
    if (needsPoll && !pollRef.current) {
      pollRef.current = setInterval(loadDocuments, 2000);
    } else if (!needsPoll && pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
    return () => {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, [documents, loadDocuments]);

  const handleUpload = async (file: File) => {
    setUploading(true);
    setError(null);
    try {
      const result = await api.uploadDocument(file);
      await loadDocuments();
      setSelectedIds((prev) => new Set(prev).add(result.document_id));
    } finally {
      setUploading(false);
    }
  };

  const handleSelect = (id: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteDocument(id);
      setSelectedIds((prev) => {
        const next = new Set(prev);
        next.delete(id);
        return next;
      });
      await loadDocuments();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  };

  const handleSend = async (query: string) => {
    setError(null);
    const userMsg: ChatMessage = {
      id: uid(),
      role: "user",
      content: query,
      timestamp: new Date(),
    };
    updateSession(activeSession, (prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const documentIds =
        selectedIds.size > 0 ? Array.from(selectedIds) : undefined;
      const response = await api.chat({
        query,
        document_ids: documentIds,
        llm_tier: llmTier,
        top_k: topK,
        use_cache: !skipCacheRef.current,
      });
      skipCacheRef.current = false;

      const assistantMsg: ChatMessage = {
        id: uid(),
        role: "assistant",
        content: response.answer,
        sources: response.sources,
        model: response.llm_model,
        latency_ms: response.latency_ms,
        cached: response.cached,
        timestamp: new Date(),
      };
      updateSession(activeSession, (prev) => [...prev, assistantMsg]);
    } catch (err) {
      const errMsg: ChatMessage = {
        id: uid(),
        role: "assistant",
        content: `Error: ${err instanceof Error ? err.message : "Request failed"}`,
        timestamp: new Date(),
      };
      updateSession(activeSession, (prev) => [...prev, errMsg]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ height: "100%", display: "flex", flexDirection: "column" }}>
      <Header />
      {error && (
        <div className="error-banner">
          {error}
          <button
            style={{ marginLeft: 12, color: "inherit" }}
            onClick={() => setError(null)}
          >
            ✕
          </button>
        </div>
      )}
      <div className="layout">
        <aside className="sidebar">
          <div className="panel-header">
            Documents
            <button className="refresh-btn" onClick={loadDocuments}>↻</button>
          </div>
          <UploadZone onUpload={handleUpload} uploading={uploading} />
          <DocumentList
            documents={documents}
            selectedIds={selectedIds}
            onSelect={handleSelect}
            onDelete={handleDelete}
          />
        </aside>
        <main className="main">
          <ChatPanel
            messages={messages}
            loading={loading}
            llmTier={llmTier}
            topK={topK}
            onLlmTierChange={setLlmTier}
            onTopKChange={setTopK}
            onSend={handleSend}
            onNewChat={handleNewChat}
            selectedCount={selectedIds.size}
            selectedLabels={selectedLabels}
          />
          <MetricsBar />
        </main>
      </div>
    </div>
  );
}
