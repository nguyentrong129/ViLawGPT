"""Download and check articles 1–5 of decree 293/2025/NĐ-CP.

The geographical annex is available on the source page, outside the articles.
Run with python data_pipeline/builders/expand_law.py. Requires no third-party imports.
"""

import gzip
import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path
from urllib.request import urlopen

DATA = Path(__file__).resolve().parents[1] / "data"
ID = "215832"
NUMBER = "293/2025/NĐ-CP"
TITLE = "Quy định mức lương tối thiểu đối với người lao động làm việc theo hợp đồng lao động"
DETAIL = "https://vanban.chinhphu.vn/?classid=1&docid=215832&pageid=27160&typegroupid=4"
SOURCE = "https://xaydungchinhsach.chinhphu.vn/nghi-dinh-so-293-2025-nd-cp-quy-dinh-muc-luong-toi-thieu-doi-voi-nguoi-lao-dong-lam-viec-theo-hop-dong-lao-dong-119251110172808433.htm"
# All five headings, 25 provision paragraphs and five table rows (including header).
DIGEST = "597dfc244e244049c4bc453d739c9b48e97a99b1b878b5e1e1b58f1e54787e28"


def fetch(url):
    with urlopen(url, timeout=25) as response:
        if response.geturl() != url:
            raise ValueError("Unexpected redirect for " + url)
        raw = response.read()
    return (gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw).decode("utf-8")


def clean(s):
    return " ".join(html.unescape(re.sub(r"<[^>]*>", "", s)).split())


def table(match):
    rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", match[0], re.S)
    cells = [re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.S) for row in rows]
    if len(cells) != 5 or any(len(row) != 3 for row in cells):
        raise ValueError("Unexpected regional wage table")
    return "".join("<p>" + " | ".join(clean(c) for c in row) + "</p>" for row in cells)


def articles(page):
    start = page.index('<h4><b><span lang="vi">Điều 1. Phạm vi điều chỉnh')
    stop = page.index("<h2", start)
    if "Phụ lục" not in page[stop:stop+100] or NUMBER not in page[:start]:
        raise ValueError("Unknown document or article boundaries")
    section = re.sub(r"<table\b[^>]*>.*?</table>", table, page[start:stop], flags=re.S)
    blocks = re.findall(r"<(h4|p)\b[^>]*>(.*?)</\1>", section, re.S)
    lines = [clean(t) for _, t in blocks if clean(t)]
    if hashlib.sha256("\n".join(lines).encode()).hexdigest() != DIGEST:
        raise ValueError("Source text changed. Review against the signed official document.")
    parts = {}
    for line in lines:
        if match := re.match(r"^Điều (\d+)\. ", line):
            index = int(match[1])
            if index != len(parts) + 1:
                raise ValueError("Unexpected article number")
            parts[index] = [NUMBER, "Nghị định " + TITLE, line]
        else:
            parts[len(parts)].append(line)
    if len(parts) != 5:
        raise ValueError("Missing articles")
    return {f"{ID}_{i}": unicodedata.normalize("NFC", "\n".join(v)) for i, v in parts.items()}


def build():
    catalog = json.loads((DATA / "catalog.json").read_text(encoding="utf-8"))
    if any(row["id"] == ID or row["so_hieu"] == NUMBER for row in catalog):
        raise ValueError("Document already in catalog")
    fields = {clean(t) for t in re.findall(r"<td\b[^>]*>(.*?)</td>", fetch(DETAIL), re.S)}
    if not {NUMBER, "10-11-2025", TITLE} <= fields:
        raise ValueError("Official document metadata changed")
    return {
        "url": SOURCE,
        "number": NUMBER,
        "meta": {
            "id": ID,
            "so_hieu": NUMBER,
            "ten_van_ban": f"Nghị định số {NUMBER} {TITLE}",
            "trang_thai_hieu_luc": "Chưa xác minh",
            "ngay_ban_hanh": "2025-11-10T00:00:00",
            "url_chi_tiet": DETAIL,
        },
        "articles": articles(fetch(SOURCE)),
    }


if __name__ == "__main__":
    record = build()
    path = DATA / "expanded" / f"{ID}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path, len(record["articles"]))
