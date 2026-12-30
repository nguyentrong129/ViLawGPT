"""Recover law 68/2025/QH15 from its archived VBPL page without touching the index.

Run from the project root with python data_pipeline/builders/supplement.py.
Official metadata cross-check: https://vanban.chinhphu.vn/?docid=214597&pageid=27160
"""

import hashlib
import html
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCE = DATA / "processed/json/179942.json"
OUTPUT = DATA / "supplement/179942.json"
NUMBER = "68/2025/QH15"
TITLE = "Luật Quản lý và đầu tư vốn nhà nước tại doanh nghiệp"
URL = "https://vbpl.vn/van-ban/chi-tiet/--179942"
# Pin the normalized header and text of all 59 articles to the reviewed snapshot.
DIGEST = "cb36236a0fc89267b5b953a429b202cfd8fa3f0f0a842456c803b1c83d8abc92"


def extract(record):
    attrs = record["thuoc_tinh"]
    page = record["noi_dung"]
    if not (
        record["doc_id"] == attrs["id"] == page["id"] == "179942"
        and attrs["so_hieu"] == NUMBER
        and attrs["url_chi_tiet"] == URL
        and attrs["ten_van_ban"] == f"{TITLE} số {NUMBER}"
    ):
        raise ValueError("Unexpected law identifier or title")

    # The snapshot contains duplicate text in scripts. Only visible Word
    # paragraphs make up the law, with inline a/b/i markup inside each one.
    body = re.sub(r"<(script|style).*?</\1>", "", page["content_html"], flags=re.DOTALL)
    lines = [
        " ".join(html.unescape(re.sub("<[^>]*>", "", p)).split())
        for p in re.findall(r"<p\b[^>]*>(.*?)</p>", body, re.DOTALL)
    ]
    end = next(
        i for i, line in enumerate(lines) if line.startswith("Luật này được Quốc hội ")
    )
    text = "\n".join(lines[:end])
    if hashlib.sha256(text.encode()).hexdigest() != DIGEST:
        raise ValueError(
            "Source text changed. Review the VBPL snapshot before rebuilding."
        )

    expected = list(range(1, 60))
    anchors = [int(i) for i in re.findall(r'name="dieu_(\d+)"', body)]
    if anchors != expected:
        raise ValueError("Missing or duplicate article anchor")

    articles = {}
    current = None
    for line in lines[:end]:
        if re.match(r"^(?:Chương [IVX]+$|Mục \d+\.)", line):
            current = None
        elif match := re.match(r"^Điều (\d+)\. .+", line):
            current = int(match[1])
            if current in articles:
                raise ValueError("Duplicate article")
            articles[current] = [NUMBER, TITLE, line]
        elif current is not None and line:
            articles[current].append(line)
    if list(articles) != expected or any(len(v) < 4 for v in articles.values()):
        raise ValueError("Incomplete articles")
    if not articles[59][-1].startswith("9. Báo cáo của Chính phủ"):
        raise ValueError("Incomplete transitional provisions")

    return {
        "url": URL,
        "number": NUMBER,
        "articles": {f"179942_{i}": "\n".join(v) for i, v in articles.items()},
    }


if __name__ == "__main__":
    data = extract(json.loads(SOURCE.read_text(encoding="utf-8")))
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(OUTPUT, len(data["articles"]))
