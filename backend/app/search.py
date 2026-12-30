import hashlib
import itertools
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from threading import Lock

import faiss
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .scope import should_refuse

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_pipeline/data"
MODELS = ROOT / ".models"
SUPPLEMENTS = {
    "179942": ("supplement", "68/2025/QH15", 59),
    "215832": ("expanded", "293/2025/NĐ-CP", 5),
    "218107": ("expanded", "161/2026/NĐ-CP", 7),
}
EXPANDED_URLS = {
    "215832": "https://vanban.chinhphu.vn/?classid=1&docid=215832&pageid=27160&typegroupid=4",
    "218107": "https://vanban.chinhphu.vn/?classid=1&docid=218107&orggroupid=2&pageid=27160",
}
EXCLUDE = {
    "va",
    "la",
    "co",
    "cua",
    "cho",
    "nhung",
    "duoc",
    "gi",
    "nao",
    "thi",
    "cac",
    "ve",
    "bao",
    "nhieu",
    "khong",
    "se",
    "phai",
    "nhu",
    "the",
    "toi",
    "hoi",
    "xin",
    "hay",
    "mot",
    "theo",
    "trong",
    "khi",
    "nay",
    "tai",
    "quy",
    "dinh",
    "phap",
    "luat",
    "giup",
    "lau",
    "vay",
    "de",
    "voi",
}


def norm(text):
    s = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return " ".join(
        re.findall("[a-z0-9]+", "".join(c for c in s if not unicodedata.combining(c)))
    )


def terms(text):
    words = norm(text).split()
    return [x for x in words if x not in EXCLUDE] + [
        a + " " + b
        for a, b in itertools.pairwise(words)
        if a not in EXCLUDE or b not in EXCLUDE
    ]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


ALIASES = {
    "bllđ": "Bộ luật Lao động",
    "blds": "Bộ luật Dân sự",
    "blttds": "Bộ luật Tố tụng dân sự",
    "hđlđ": "hợp đồng lao động",
    "ctcp": "công ty cổ phần",
    "tnhh": "trách nhiệm hữu hạn",
    "gtgt": "giá trị gia tăng",
    "tndn": "thu nhập doanh nghiệp",
    "tncn": "thu nhập cá nhân",
}


def expand(text):
    return re.sub(r"\b\w+\b", lambda m: ALIASES.get(m[0].casefold(), m[0]), text)


class Engine:
    def __init__(self, *, baseline=False, bm25=False, expanded=True, scope_gate=True):
        self.scope_gate = scope_gate and not baseline
        self.bm25 = bm25
        self.baseline = baseline
        p = DATA / "processed"
        self.keys = read(p / "vilaw_keys.json")
        self.articles = read(DATA / "articles.json")
        self.catalog = {r["id"]: r for r in read(DATA / "catalog.json")}
        raw = p / "vilaw_index.faiss"
        if (
            hashlib.sha256(raw.read_bytes()).hexdigest()
            != "7b7afca9b1fc33ffc341abea9de77db43b06670c863965c8eb13546f0b3e1ada"
        ):
            raise ValueError("Unexpected competition index")
        self.index = faiss.read_index(str(raw))
        if (
            self.index.ntotal != len(self.keys)
            or set(self.keys) != self.articles.keys()
        ):
            raise ValueError("Mismatched FAISS keys")
        self.tokenizer = Tokenizer.from_file(str(MODELS / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 3
        self.model = ort.InferenceSession(
            str(MODELS / "model_qint8_avx512_vnni.onnx"),
            opt,
            providers=["CPUExecutionProvider"],
        )
        self.lock = Lock()
        if not baseline:
            for doc, (folder, number, count) in SUPPLEMENTS.items():
                if expanded or folder == "supplement":
                    self.add_supplement(doc, folder, number, count)
        self.positions = {key: i for i, key in enumerate(self.keys)}
        self.head = []
        self.tf = []
        self.names = {
            k: norm(v["ten_van_ban"].split(" số ")[0]) for k, v in self.catalog.items()
        }
        counts = Counter()
        self.lengths = []
        for k in self.keys:
            text = self.articles[k]
            self.head.append(set(terms(text.splitlines()[2])))
            tf = Counter(terms(text if bm25 else text[:2200]))
            self.lengths.append(sum(tf.values()))
            self.tf.append(tf)
            counts.update(tf.keys())
        self.avg_len = sum(self.lengths) / len(self.lengths)
        self.idf = {
            t: math.log(1 + (len(self.keys) - n + 0.5) / (n + 0.5))
            for t, n in counts.items()
        }

    def add_supplement(self, doc, folder, number, count):
        path = DATA / folder / f"{doc}.npz"
        if not path.exists():
            return
        source = path.with_suffix(".json")
        record = read(source)
        articles = record["articles"]
        if record["number"] != number or any(
            not text.startswith(number + "\n") for text in articles.values()
        ):
            raise ValueError("Supplement number mismatch")
        if folder == "expanded":
            meta = record["meta"]
            if (
                doc in self.catalog
                or meta["id"] != doc
                or meta["so_hieu"] != number
                or meta["url_chi_tiet"] != EXPANDED_URLS[doc]
                or any(item["so_hieu"] == number for item in self.catalog.values())
            ):
                raise ValueError("Expanded document metadata mismatch")
        else:
            meta = self.catalog[doc]
        with np.load(path, allow_pickle=False) as pack:
            matrix = pack["vectors"]
            if (
                str(pack["digest"]) != hashlib.sha256(source.read_bytes()).hexdigest()
                or list(articles) != [f"{doc}_{n}" for n in range(1, count + 1)]
                or self.articles.keys() & articles.keys()
                or matrix.shape != (len(articles), self.index.d)
                or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4)
            ):
                raise ValueError("Supplement mismatch")
        self.index.add(matrix)
        self.catalog[doc] = meta
        self.keys.extend(articles)
        self.articles.update(articles)

    def encode(self, text):
        with self.lock:
            ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
            out = self.model.run(
                None, {"input_ids": ids, "attention_mask": np.ones_like(ids)}
            )[0]
            v = out.mean(axis=1)
            return v / np.linalg.norm(v)

    def lookup(self, q, limit=5):
        if not self.baseline:
            q = expand(q)
        tokens = set(terms(q))
        if not tokens:
            return []
        known = tokens & self.idf.keys()
        if not known:
            return []
        direct = re.search(r"\bdieu (\d+)\b", norm(q))
        number = re.search(r"\b\d{1,3}/\d{4}/[\wĐ-]+", q, re.IGNORECASE)
        if (
            not self.baseline
            and number
            and not any(
                m["so_hieu"].casefold() == number[0].casefold()
                for m in self.catalog.values()
            )
        ):
            return []
        normalized = norm(q)
        named = {doc for doc, n in self.names.items() if len(n) > 7 and n in normalized}
        if direct and number and not self.baseline:
            # Exact identifiers do not need a semantic nearest-neighbor search.
            candidates = [
                self.positions[key]
                for doc, m in self.catalog.items()
                if m["so_hieu"].casefold() == number[0].casefold()
                and (key := f"{doc}_{direct[1]}") in self.positions
            ]
            if not candidates:
                return []
            matches = [(idx, 1.0) for idx in candidates]
        else:
            d, ii = self.index.search(self.encode("query: " + q), len(self.keys))
            if not direct and not number and not named and d[0, 0] < 0.805:
                return []
            if self.scope_gate and not (direct or number) and should_refuse(q, float(d[0, 0])):
                return []
            matches = zip(ii[0], d[0], strict=True)
        if not self.baseline and direct and not (number or named):
            short = norm(q)
            if re.fullmatch(r"(?:khoan \d+ )?dieu \d+", short):
                return []
        if direct and not number and not named and len(norm(q).split()) <= 2:
            return []
        weight = 8 + sum(self.idf[t] for t in known)
        scored = []
        for idx, distance in matches:
            k = self.keys[idx]
            doc, no = k.rsplit("_", 1)
            meta = self.catalog[doc]
            if named and doc not in named:
                continue
            if direct and no != direct[1]:
                continue
            if number and number[0].casefold() != meta["so_hieu"].casefold():
                continue
            tf = self.tf[idx]
            shared = known.intersection(tf)
            lexical = sum(
                self.idf[w] * (tf[w] / (tf[w] + 1) + int(w in self.head[idx]))
                for w in shared
            )
            similarity = float(distance)
            if not self.bm25:
                score = similarity + 0.095 * lexical / weight
            else:
                # BM25 on the full article, with extra weight for title phrases.
                penalty = 1.2 * (0.35 + 0.65 * self.lengths[idx] / self.avg_len)
                bm25 = sum(
                    self.idf[w]
                    * (1.5 if " " in w else 1.0)
                    * (2.2 * tf[w] / (tf[w] + penalty) + 1.7 * (w in self.head[idx]))
                    for w in shared
                )
                score = similarity + 0.055 * bm25 / weight
            if direct and number:
                score += 1
            scored.append((score, k, similarity, shared))
        sources = []
        seen = set()
        for _, k, sim, shared in sorted(scored, reverse=True, key=lambda x: x[0]):
            doc, no = k.rsplit("_", 1)
            meta = self.catalog[doc]
            ref = (meta["so_hieu"], no)
            if ref in seen:
                continue
            if not (direct and (number or named)) and (
                sim < 0.77
                or not shared
                or (not any(" " in t for t in shared) and sim < 0.81)
            ):
                continue
            lines = self.articles[k].strip().splitlines()
            body = "\n".join(lines[3:]).strip()
            if not body:
                continue
            blocks = [s.strip() for s in body.splitlines() if s.strip()]

            def strength(s):
                return (
                    sum(self.idf.get(w, 0) for w in tokens.intersection(terms(s)))
                    / max(1, len(s) / 300) ** 0.4
                )

            clause = (
                re.search(r"\bkhoan (\d+)\b", norm(q))
                if direct and not self.baseline
                else None
            )
            focus = max(range(len(blocks)), key=lambda i: strength(blocks[i]))
            quote = blocks[focus]
            if clause:
                match = re.search(
                    rf"(?ms)^{clause[1]}[.)]\s+.*?(?=^\d+[.)]\s+|\Z)", body
                )
                if not match:
                    continue
                quote = match[0].strip()
            elif " | " in body and (
                " | " in quote or " | " in blocks[min(focus + 1, len(blocks) - 1)]
            ):
                # Keep the table header, units and all rows when selecting a table
                # cell or its introductory paragraph as the evidence.
                lo = hi = focus
                while lo and " | " in blocks[lo]:
                    lo -= 1
                while hi + 1 < len(blocks) and " | " in blocks[hi + 1]:
                    hi += 1
                quote = "\n".join(blocks[lo : hi + 1])
            elif len(body) <= 1100:
                quote = body
            elif len(quote) > 950:
                quote = quote[:950] + "…"
            seen.add(ref)
            sources.append(
                {
                    "key": k,
                    "number": ref[0],
                    "article": no,
                    "title": lines[2].strip(),
                    "law": meta["ten_van_ban"],
                    "status": meta["trang_thai_hieu_luc"],
                    "issued": meta["ngay_ban_hanh"][:10],
                    "url": meta["url_chi_tiet"]
                    if doc in EXPANDED_URLS
                    else f"https://vbpl.vn/van-ban/chi-tiet/--{doc}",
                    "excerpt": quote,
                    "text": body,
                }
            )
            if len(sources) >= limit:
                break
        return sources
