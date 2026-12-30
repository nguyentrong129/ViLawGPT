import pytest

from backend.app.search import DATA, Engine, read
from data_pipeline.builders.public_wages import DETAIL, SHA256, SOURCE, articles


def test_signed_publication():
    record = read(DATA / "expanded/218107.json")
    assert record["url"] == SOURCE
    assert record["pdf_sha256"] == SHA256
    assert record["meta"]["ngay_co_hieu_luc"].startswith("2026-07-01")
    with pytest.raises(ValueError, match="PDF changed"):
        articles(b"damaged file")


def test_public_wages_sources():
    engine = Engine()
    for n in range(1, 8):
        hits = engine.lookup(f"Điều {n} Nghị định 161/2026/NĐ-CP")
        assert [hit["key"] for hit in hits] == [f"218107_{n}"]
        assert hits[0]["status"] == "Chưa xác minh"
        assert hits[0]["url"] == DETAIL
        assert "CÔNG BÁO/Số" not in hits[0]["text"]
        assert "TM. CHÍNH PHỦ" not in hits[0]["text"]
    assert not engine.lookup("Điều 8 Nghị định 161/2026/NĐ-CP")
    for q in (
        "Khoản 2 Điều 3 Nghị định 161/2026/NĐ-CP",
        "Mức lương cơ sở của cán bộ công chức từ ngày 01 tháng 7 năm 2026 là bao nhiêu?",
    ):
        hit = engine.lookup(q)[0]
        assert hit["key"] == "218107_3"
        assert "2.530.000 đồng/tháng" in hit["excerpt"]
        assert hit["excerpt"] in hit["text"]
