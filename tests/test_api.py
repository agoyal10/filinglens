import time

import pytest
from fastapi.testclient import TestClient

from filinglens import api


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "API_KEYS", {"k1"})
    monkeypatch.setattr(api, "RATE_LIMIT_PER_HOUR", 3)
    api._calls.clear()
    return TestClient(api.app)  # no lifespan: the MCP server is not needed here


def test_health_is_public(client):
    assert client.get("/health").json()["status"] == "ok"


def test_requires_api_key(client):
    assert client.post("/ask", json={"question": "What was Apple's revenue?"}).status_code == 401
    assert client.post("/ask", json={"question": "x?"}, headers={"X-API-Key": "wrong"}).status_code == 401


def test_daily_budget_blocks_before_any_model_call(client, monkeypatch):
    monkeypatch.setattr(api, "DAILY_BUDGET_USD", 1.0)
    api._spend.update(day=time.strftime("%Y-%m-%d", time.gmtime()), usd=1.5)
    try:
        r = client.post("/ask", json={"question": "What was Apple's revenue?"}, headers={"X-API-Key": "k1"})
        assert r.status_code == 503
    finally:
        api._spend.update(day="", usd=0.0)


def test_rate_limit_per_key(client, monkeypatch):
    monkeypatch.setattr(api, "DAILY_BUDGET_USD", 0.0)  # every allowed request stops at the budget (503)
    codes = [client.post("/ask", json={"question": "What was Apple's revenue?"}, headers={"X-API-Key": "k1"}).status_code
             for _ in range(4)]
    assert codes == [503, 503, 503, 429]


def test_ingest_validates_ticker(client):
    r = client.post("/ingest", json={"ticker": "TSLA", "fiscal_year": 2024}, headers={"X-API-Key": "k1"})
    assert r.status_code == 422
