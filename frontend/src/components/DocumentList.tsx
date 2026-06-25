import type { DocumentInfo } from "../types";

interface DocumentListProps {
  documents: DocumentInfo[];
  selectedIds: Set<string>;
  onSelect: (id: string) => void;
  onDelete: (id: string) => void;
}

function formatIcon(format: string) {
  return format.toUpperCase().slice(0, 3);
}

function formatDate(dateStr: string) {
  return new Date(dateStr).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function DocumentList({
  documents,
  selectedIds,
  onSelect,
  onDelete,
}: DocumentListProps) {
  if (documents.length === 0) {
    return (
      <div className="doc-empty">
        No documents yet.
        <br />
        Upload a file to get started.
      </div>
    );
  }

  return (
    <div className="doc-list">
      {documents.map((doc) => (
        <div
          key={doc.document_id}
          className={`doc-item ${selectedIds.has(doc.document_id) ? "selected" : ""}`}
          onClick={() => onSelect(doc.document_id)}
        >
          <div className="doc-icon">{formatIcon(doc.format)}</div>
          <div className="doc-info">
            <div className="doc-name">{doc.filename}</div>
            <div className="doc-meta">{formatDate(doc.created_at)}</div>
            <span className={`doc-status ${doc.status}`}>
              {doc.status === "processing" && "⏳ "}
              {doc.status === "completed" && "✓ "}
              {doc.status === "failed" && "✗ "}
              {doc.status}
              {doc.status === "completed" && ` · ${doc.chunk_count} chunks`}
            </span>
            {doc.error && (
              <div className="upload-error" style={{ marginTop: 4 }}>
                {doc.error}
              </div>
            )}
          </div>
          <button
            className="doc-delete"
            title="Delete"
            onClick={(e) => {
              e.stopPropagation();
              onDelete(doc.document_id);
            }}
          >
            ✕
          </button>
        </div>
      ))}
    </div>
  );
}
