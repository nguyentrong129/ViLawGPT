import pytest
from fastapi.testclient import TestClient

from backend.app import comparison
from backend.app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_input_and_abstention(client):
    for payload in (
        {"query": "   "},
        {"query": "x" * 651},
        {"query": "abc", "extra": 1},
    ):
        assert client.post("/compare", json=payload).status_code == 422
    response = client.post("/compare", json={"query": "Thời tiết Đà Nẵng ngày mai"})
    assert response.status_code == 200
    methods = response.json()["methods"]
    assert len(methods) == 5 and all(not m["hits"] and m["reason"] for m in methods)


def test_rrf():
    assert comparison.rrf(["a", "b"], ["c", "b"]) == ["b", "a", "c"]
    assert len(comparison.rrf(list(range(35)), list(range(35)))) == 30


def test_missing_adapter(client, monkeypatch):
    def absent(*args):
        raise FileNotFoundError("private/path")

    monkeypatch.setattr(comparison, "load_dense", absent)
    data = client.post("/compare", json={"query": "Điều 25 Bộ luật Lao động"}).json()
    assert "private/path" not in str(data)
    for method in data["methods"][:2]:
        assert method["hits"][0]["key"] == "139264_25"
    for method in data["methods"][2:]:
        assert not method["hits"] and method["reason"]


def test_fusion_and_citations(client, monkeypatch):
    runner = app.state.comparison
    monkeypatch.setattr(runner, "dense_rank", lambda query: ["139264_25", "139264_26"])
    monkeypatch.setattr(runner, "cross_rank", lambda query, ids: ids)
    methods = client.post(
        "/compare", json={"query": "Thời gian thử việc tối đa là bao lâu?"}
    ).json()["methods"]
    for method in methods:
        assert method["ms"] >= 0 and not method["reason"] and method["hits"]
        for hit in method["hits"]:
            assert comparison.verified(runner.engine, hit)
            assert hit["excerpt"].rstrip("…") in hit["text"]
            assert not comparison.verified(
                runner.engine, dict(hit, url="https://example.org")
            )
