"""Extract decree 161/2026/NĐ-CP from Công báo 290, pp. 3–9. Use pypdf==7.1.1."""

import hashlib
import io
import json
import re
import unicodedata
from urllib.request import urlopen

from data_pipeline.builders.expand_law import DATA, clean, fetch

ID = "218107"
NUMBER = "161/2026/NĐ-CP"
TITLE = "Quy định mức lương cơ sở và chế độ tiền thưởng đối với cán bộ, công chức, viên chức và lực lượng vũ trang"
DETAIL = "https://vanban.chinhphu.vn/?classid=1&docid=218107&orggroupid=2&pageid=27160"
SOURCE = "https://congbao.chinhphu.vn/van-ban/nghi-dinh-so-161-2026-nd-cp-469550.htm"
PDF = "https://congbaocdn.chinhphu.vn/180507251028987904/2026/5/29/469550-1779784276_v1_1780017044_signed.pdf"
SHA256 = "6b94d8479a7be042a1a6fae7145076ddaa78e7f370f2c4c6347d0ea4049c039e"


def articles(raw):
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Official PDF changed. Verify again before import.")
    from pypdf import PdfReader

    pages = []
    for n, page in enumerate(PdfReader(io.BytesIO(raw)).pages, 3):
        header, content = page.extract_text().split("\n", 1)
        if header.strip() != f"CÔNG BÁO/Số 290/Ngày 29-05-2026 {n}":
            raise ValueError("Unexpected page order")
        pages.append(content.strip())
    text = unicodedata.normalize("NFC", "\n".join(pages))
    if len(pages) != 7 or NUMBER not in text:
        raise ValueError("Unexpected document")
    body = text[text.index("Điều 1. Phạm vi điều chỉnh"):text.index("TM. CHÍNH PHỦ")]
    parts = {}
    for row in body.splitlines():
        line = " ".join(row.split())
        if not line:
            continue
        if re.match(r"^Điều \d+\. ", line):
            if not line.startswith(f"Điều {len(parts)+1}. "):
                raise ValueError("Unexpected article order")
            parts[f"{ID}_{len(parts)+1}"] = [NUMBER, "Nghị định " + TITLE, line]
            continue
        part = parts[f"{ID}_{len(parts)}"]
        if len(part) == 3 or re.match(r"^(?:\d+\.|[a-zđ]\)) ", line):
            part.append(line)
        else:
            part[-1] += " " + line
    if [len(v)-3 for v in parts.values()] != [1, 11, 7, 9, 13, 2, 7]:
        raise ValueError("Unexpected paragraph counts")
    return {k: "\n".join(v) for k, v in parts.items()}


def build():
    fields = {clean(t) for t in re.findall(r"<td\b[^>]*>(.*?)</td>", fetch(DETAIL), re.S)}
    if not {NUMBER, "15-05-2026", "01-07-2026", TITLE} <= fields:
        raise ValueError("Official metadata changed")
    if PDF not in fetch(SOURCE):
        raise ValueError("Check current Công báo publication")
    with urlopen(PDF, timeout=25) as response:
        records = articles(response.read())
    return {
        "url": SOURCE,
        "pdf_url": PDF,
        "pdf_sha256": SHA256,
        "number": NUMBER,
        "meta": {
            "id": ID,
            "so_hieu": NUMBER,
            "ten_van_ban": f"Nghị định số {NUMBER} {TITLE}",
            "trang_thai_hieu_luc": "Chưa xác minh",
            "ngay_ban_hanh": "2026-05-15T00:00:00",
            "ngay_co_hieu_luc": "2026-07-01T00:00:00",
            "url_chi_tiet": DETAIL,
        },
        "articles": records,
    }


if __name__ == "__main__":
    record = build()
    path = DATA / "expanded" / f"{ID}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path, len(record["articles"]))
