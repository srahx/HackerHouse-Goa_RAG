"""
API Endpoint Integration Tests using FastAPI TestClient.
"""
import pytest
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data


def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data


def test_config_endpoint():
    response = client.get("/api/config")
    assert response.status_code == 200
    data = response.json()
    assert "top_k_dense" in data


def test_query_endpoint_text():
    with TestClient(app) as test_client:
        response = test_client.post(
            "/api/query",
            data={"text": "What is RAG?", "language": "en"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "latency" in data
