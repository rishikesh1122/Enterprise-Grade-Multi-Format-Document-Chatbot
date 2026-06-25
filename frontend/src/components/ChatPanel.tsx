import { useRef, useState } from "react";
import type { ChatMessage, LLMTier, SourceChunk } from "../types";

interface ChatPanelProps {
  messages: ChatMessage[];
  loading: boolean;
  llmTier: LLMTier;
  topK: number;
  onLlmTierChange: (tier: LLMTier) => void;
  onTopKChange: (k: number) => void;
  onSend: (query: string) => void;
  onNewChat: () => void;
  selectedCount: number;
  selectedLabels: string[];
}

const SUGGESTIONS = [
  "Summarize the key points",
  "What are the main topics covered?",
  "List important dates or numbers",
  "Explain this in simple terms",
];

function chatTitle(selectedCount: number, selectedLabels: string[]): string {
  if (selectedCount === 0) return "All documents";
  if (selectedCount === 1) return selectedLabels[0] ?? "1 document";
  return `${selectedCount} documents selected`;
}

function Sources({ sources }: { sources: SourceChunk[] }) {
  if (!sources.length) return null;
  return (
    <div className="sources">
      <div className="sources-title">Sources ({sources.length})</div>
      {sources.map((s) => (
        <div key={s.chunk_id} className="source-card">
          <div className="source-header">
            <span>{(s.metadata.filename as string) ?? s.chunk_id}</span>
            <span className="source-score">{(s.score * 100).toFixed(0)}%</span>
          </div>
          <div className="source-content">{s.content}</div>
        </div>
      ))}
    </div>
  );
}

export function ChatPanel({
  messages,
  loading,
  llmTier,
  topK,
  onLlmTierChange,
  onTopKChange,
  onSend,
  onNewChat,
  selectedCount,
  selectedLabels,
}: ChatPanelProps) {
  const [input, setInput] = useState("");
  const bottomRef = useRef<HTMLDivElement>(null);

  const title = chatTitle(selectedCount, selectedLabels);
  const canNewChat = messages.length > 0 && !loading;

  const submit = () => {
    const q = input.trim();
    if (!q || loading) return;
    onSend(q);
    setInput("");
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <>
      <div className="chat-header">
        <div className="chat-header-info">
          <span className="chat-header-title">{title}</span>
          <span className="chat-header-sub">
            {selectedCount === 0
              ? "Queries search all uploaded documents"
              : "Queries filtered to selected documents"}
          </span>
        </div>
        <button
          className="new-chat-btn"
          onClick={onNewChat}
          disabled={!canNewChat}
          title="Clear chat for this document selection"
        >
          + New Chat
        </button>
      </div>

      <div className="chat-area">
        {messages.length === 0 ? (
          <div className="chat-welcome">
            <h2>Ask your documents anything</h2>
            <p>
              Upload PDF, DOCX, or XLSX files, then ask questions. Answers are
              grounded in your document content with cited sources.
            </p>
            {selectedCount > 0 && (
              <p style={{ marginTop: 12, fontSize: 13 }}>
                Chatting with: {selectedLabels.join(", ")}
              </p>
            )}
            <div className="suggestions">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  className="suggestion"
                  onClick={() => onSend(s)}
                  disabled={loading}
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <>
            {messages.map((msg) => (
              <div key={msg.id} className={`message ${msg.role}`}>
                <div className="message-bubble">
                  {msg.content}
                  {msg.role === "assistant" && msg.sources && (
                    <Sources sources={msg.sources} />
                  )}
                </div>
                {msg.role === "assistant" && (
                  <div className="message-meta">
                    {msg.model}
                    {msg.latency_ms != null && ` · ${msg.latency_ms.toFixed(0)}ms`}
                    {msg.cached && " · cached"}
                  </div>
                )}
              </div>
            ))}
            {loading && (
              <div className="message assistant">
                <div className="message-bubble">
                  <div className="loading-dots">
                    <span />
                    <span />
                    <span />
                  </div>
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </>
        )}
      </div>

      <div className="chat-input-area">
        <div className="chat-controls">
          <select
            className="control-select"
            value={llmTier}
            onChange={(e) => onLlmTierChange(e.target.value as LLMTier)}
          >
            <option value="auto">LLM: Auto</option>
            <option value="gpt">GPT</option>
            <option value="claude">Claude</option>
            <option value="llama">Llama</option>
          </select>
          <select
            className="control-select"
            value={topK}
            onChange={(e) => onTopKChange(Number(e.target.value))}
          >
            {[3, 5, 10, 15, 20].map((n) => (
              <option key={n} value={n}>Top K: {n}</option>
            ))}
          </select>
        </div>
        <div className="chat-input-row">
          <textarea
            className="chat-input"
            placeholder="Ask a question about your documents…"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            rows={1}
            disabled={loading}
          />
          <button className="send-btn" onClick={submit} disabled={loading || !input.trim()}>
            Send
          </button>
        </div>
      </div>
    </>
  );
}
