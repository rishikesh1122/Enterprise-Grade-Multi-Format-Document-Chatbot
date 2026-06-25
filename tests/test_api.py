"""API integration tests."""

import io

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
  response = client.get("/api/v1/health")
  assert response.status_code == 200
  data = response.json()
  assert data["status"] == "healthy"
  assert "version" in data
  assert "services" in data


def test_ready_endpoint():
  response = client.get("/api/v1/ready")
  assert response.status_code == 200
  assert response.json()["status"] == "ready"


def test_list_documents_empty():
  response = client.get("/api/v1/documents")
  assert response.status_code == 200
  data = response.json()
  assert "documents" in data
  assert "total" in data


def test_upload_unsupported_format():
  file_content = b"not a real file"
  response = client.post(
    "/api/v1/documents/upload",
    files={"file": ("test.txt", io.BytesIO(file_content), "text/plain")},
  )
  assert response.status_code == 400


def test_chat_endpoint():
  response = client.post(
    "/api/v1/chat",
    json={"query": "What is this about?", "top_k": 3},
  )
  assert response.status_code == 200
  data = response.json()
  assert "answer" in data
  assert "sources" in data
  assert "latency_ms" in data


def test_metrics_endpoint():
  response = client.get("/api/v1/metrics")
  assert response.status_code == 200
  data = response.json()
  assert "avg_latency_ms" in data
  assert "total_queries" in data
