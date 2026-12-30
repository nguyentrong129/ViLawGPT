import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize(
    "q,key",
    [
        ("Thời gian thử việc tối đa là bao lâu?", "139264_25"),
        ("Điều 25 Bộ luật Lao động", "139264_25"),
        ("Điều 117 của 91/2015/QH13", "95942_117"),
        ("Công ty cổ phần cần tối thiểu bao nhiêu cổ đông?", "142847_111"),
        ("Điều kiện có hiệu lực của giao dịch dân sự là gì?", "95942_117"),
        ("Thời tiết Đà Nẵng ngày mai", None),
        ("Cách nấu phở bò ngon", None),
        ("Điều 99999 Bộ luật Lao động", None),
    ],
)
def test_query(client, monkeypatch, q, key):
    monkeypatch.delenv("VILAW_GEMINI_KEY", raising=False)
    out = client.post("/api/chat", json={"question": q}).json()
    if not key:
        assert out["mode"] == "empty" and not out["sources"]
        return
    first = out["sources"][0]
    assert first["key"] == key
    assert out["answer"].rstrip("…") in first["text"]
    assert first["url"].startswith("https://vbpl.vn/")
    assert len({(x["number"], x["article"]) for x in out["sources"]}) == len(
        out["sources"]
    )


def test_api(client):
    assert client.get("/health").json()["articles"] == 2623
    assert client.get("/").status_code == 200
    for q in ("   ", "x" * 651):
        assert client.post("/api/chat", json={"question": q}).status_code == 422


def test_fallback(client, monkeypatch):
    import httpx

    def offline(*a, **kw):
        raise httpx.ConnectError("offline")

    monkeypatch.setenv("VILAW_GEMINI_KEY", "test-only")
    monkeypatch.setattr(httpx, "post", offline)
    assert (
        client.post(
            "/api/chat", json={"question": "Thời gian thử việc tối đa là bao lâu?"}
        ).json()["mode"]
        == "extract"
    )


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Điều 25 BLLĐ", "139264_25"),
        ("Điều 117 BLDS", "95942_117"),
        ("Điều 1 của 68/2025/QH15", "179942_1"),
        ("Điều 59 của 68/2025/QH15", "179942_59"),
        ("Khoản 999 Điều 25 BLLĐ", None),
        ("Khoản 2 Điều 25", None),
    ],
)
def test_precise_source(client, query, expected, monkeypatch):
    monkeypatch.delenv("VILAW_GEMINI_KEY", raising=False)
    hits = client.post("/api/chat", json={"question": query}).json()["sources"]
    assert (hits[0]["key"] if hits else None) == expected


def test_clause(client, monkeypatch):
    monkeypatch.delenv("VILAW_GEMINI_KEY", raising=False)
    out = client.post("/api/chat", json={"question": "Khoản 2 Điều 25 BLLĐ"}).json()
    assert out["answer"].startswith("2. ")
    assert out["answer"] in out["sources"][0]["text"]
    assert "3. " not in out["answer"]


def test_preserved_supplement(client):
    from backend.app.search import DATA, read

    articles = read(DATA / "supplement/179942.json")["articles"]
    engine = client.app.state.engine
    assert list(articles) == [f"179942_{i}" for i in range(1, 60)]
    for key, text in articles.items():
        assert engine.articles[key] == text
        article = key.split("_")[1]
        hits = engine.lookup(f"Điều {article} của 68/2025/QH15")
        assert [hit["key"] for hit in hits] == [key]


def test_expanded_sources(client, monkeypatch):
    monkeypatch.delenv("VILAW_GEMINI_KEY", raising=False)
    for n in range(1, 6):
        q = f"Điều {n} Nghị định 293/2025/NĐ-CP"
        hits = client.post("/api/chat", json={"question": q}).json()["sources"]
        assert [hit["key"] for hit in hits] == [f"215832_{n}"]
        assert hits[0]["status"] == "Chưa xác minh"
        assert (
            hits[0]["url"]
            == "https://vanban.chinhphu.vn/?classid=1&docid=215832&pageid=27160&typegroupid=4"
        )
    assert not client.app.state.engine.lookup("Điều 6 Nghị định 293/2025/NĐ-CP")


@pytest.mark.parametrize(
    "q",
    [
        "Khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP",
        "Mức lương tối thiểu vùng I là bao nhiêu?",
    ],
)
def test_expanded_table(client, monkeypatch, q):
    monkeypatch.delenv("VILAW_GEMINI_KEY", raising=False)
    out = client.post("/api/chat", json={"question": q}).json()
    assert out["sources"][0]["key"] == "215832_3"
    assert "đồng/tháng" in out["answer"]
    assert "Vùng I | 5.310.000 | 25.500" in out["answer"]
    assert out["answer"] in out["sources"][0]["text"]
