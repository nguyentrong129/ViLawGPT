"""Offline, serialized retrieval comparison. The chat engine controls abstention."""

import re
from threading import Lock
from time import perf_counter

import numpy as np

from backend.scripts import bm25_gpu_control as bm25

from . import search
from .search import MODELS, expand, norm

CROSS_ADAPTER = MODELS / "reranker/adapter"
NAMES = ("E5 web", "BM25", "E5 LoRA", "RRF", "Cross-Encoder LoRA")
CPU_LOCK = Lock()
NOTE = (
    "Tra cứu trong kho cục bộ, không xác nhận hiệu lực hiện tại. "
    "Mỗi thời gian chỉ đo bước tương ứng, gồm nạp mô hình lần đầu. "
    "RRF kết hợp 30 kết quả đầu mỗi nhánh với k = 60."
)


def rrf(*rankings):
    scores = {}
    for ranking in rankings:
        for i, key in enumerate(ranking[:30], 1):
            scores[key] = scores.get(key, 0.0) + 1 / (60 + i)
    return sorted(scores, key=scores.get, reverse=True)[:30]


def verified(engine, hit):
    doc, no = hit["key"].rsplit("_", 1)
    meta = engine.catalog[doc]
    approved = getattr(
        search, "EXPANDED_URLS", {"215832": getattr(search, "EXPANDED_URL", None)}
    )
    url = approved.get(doc, f"https://vbpl.vn/van-ban/chi-tiet/--{doc}")
    return (
        doc.isdecimal()
        and bool(url)
        and hit["url"] == meta["url_chi_tiet"] == url
        and hit["number"] == meta["so_hieu"]
        and hit["article"] == no
    )


def load_dense(docs):
    from backend.scripts import local_v3 as v3

    if not v3.INDEX.is_file() or not v3.ADAPTER.is_dir():
        raise FileNotFoundError
    v3.torch.set_num_threads(3)
    with np.load(v3.INDEX, allow_pickle=False) as data:
        keys, vectors = data["keys"].tolist(), data["vectors"]
        if (
            str(data["digest"]) != v3.identity({key: docs[key] for key in keys})
            or len(set(keys)) != len(keys)
            or vectors.shape != (len(keys), 384)
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Index mismatch")
    tokenizer, model = v3.encoder()

    def rank(query):
        scores = vectors @ v3.embed(tokenizer, model, ["query: " + query], 64)[0]
        return [keys[i] for i in np.argsort(-scores, kind="stable")]

    rank.indexed = frozenset(keys)
    return rank


def load_cross():
    if not (CROSS_ADAPTER / "adapter_model.safetensors").is_file():
        raise FileNotFoundError
    from backend.scripts import local_v3 as v3

    opts = {"revision": v3.CROSS_REV, "local_files_only": True}
    tokenizer = v3.AutoTokenizer.from_pretrained(v3.CROSS, **opts)
    base = v3.AutoModelForSequenceClassification.from_pretrained(
        v3.CROSS, use_safetensors=True, **opts
    )
    model = (
        v3.PeftModel.from_pretrained(base, CROSS_ADAPTER, local_files_only=True)
        .merge_and_unload()
        .eval()
    )

    @v3.torch.inference_mode()
    def rank(query, docs, candidates):
        scores = []
        for i in range(0, len(candidates), 4):
            group = candidates[i : i + 4]
            inputs = tokenizer(
                [query[:400]] * len(group),
                [docs[key][:4000] for key in group],
                padding=True,
                max_length=256,
                truncation=True,
                return_tensors="pt",
            )
            scores.extend(model(**inputs).logits.flatten().tolist())
        if len(scores) != len(candidates) or not np.isfinite(scores).all():
            raise ValueError("Unexpected logits")
        return [candidates[i] for i in np.argsort(-np.asarray(scores), kind="stable")]

    return rank


class Comparison:
    def __init__(self, engine):
        self.engine = engine
        self.docs = {
            k: text
            for k, text in engine.articles.items()
            if len(text.strip().splitlines()) > 3
        }
        self.lexical = self.dense = self.cross = None

    def bm25_rank(self, query):
        if self.lexical is None:
            self.lexical = bm25.build(self.docs.copy())
        keys, postings = self.lexical
        scores = np.zeros(len(keys))
        for token in bm25.tokenize(query):
            if token in postings:
                rows, values = postings[token]
                scores[rows] += values
        return [keys[i] for i in np.argsort(-scores, kind="stable") if scores[i] > 0]

    def dense_rank(self, query):
        if self.dense is None:
            self.dense = load_dense(self.docs)
        return self.dense(query)

    def cross_rank(self, query, candidates):
        if self.cross is None:
            self.cross = load_cross()
        return self.cross(query, self.docs, candidates)

    def compare(self, query):
        with CPU_LOCK:
            return self._compare(query)

    def _compare(self, query):
        methods = []
        engine = self.engine
        started = perf_counter()
        hits = [h for h in engine.lookup(query, 5) if verified(engine, h)]
        refused = "Chưa tìm thấy căn cứ phù hợp trong kho."
        methods.append(
            {
                "name": NAMES[0],
                "ms": round((perf_counter() - started) * 1000, 2),
                "hits": hits,
                "reason": "" if hits else refused,
            }
        )
        if not hits:
            methods.extend(
                {"name": n, "ms": 0, "hits": [], "reason": refused} for n in NAMES[1:]
            )
            return {"methods": methods, "note": NOTE}

        normalized = norm(expand(query))
        direct = re.search(r"\bdieu (\d+)\b", normalized)
        number = re.search(r"\b\d{1,3}/\d{4}/[\wĐ-]+", query, re.IGNORECASE)
        named = {d for d, n in engine.names.items() if len(n) > 7 and n in normalized}
        cache = {h["key"]: h for h in hits}

        def filter_keys(keys):
            seen = set()
            result = []
            for key in keys:
                doc, no = key.rsplit("_", 1)
                code = engine.catalog[doc]["so_hieu"]
                if (
                    (direct and no != direct[1])
                    or (number and code.casefold() != number[0].casefold())
                    or (named and doc not in named)
                ):
                    continue
                if (code, no) in seen:
                    continue
                seen.add((code, no))
                result.append(key)
                if len(result) == 30:
                    break
            return result

        def render(keys):
            result = []
            for key in keys:
                if key not in cache:
                    doc, no = key.rsplit("_", 1)
                    code = engine.catalog[doc]["so_hieu"]
                    # Ask Engine to render the authoritative citation, including tables.
                    for h in engine.lookup(f"Điều {no} của {code} {query}", 1):
                        if verified(engine, h) and (h["number"], h["article"]) == (
                            code,
                            no,
                        ):
                            cache[key] = h
                if key in cache:
                    result.append(cache[key])
                if len(result) == 5:
                    break
            return result

        def run(name, compute, enabled=True):
            started = perf_counter()
            keys, results, reason = [], [], ""
            if enabled:
                try:
                    keys = filter_keys(compute())
                    results = render(keys)
                    if not results:
                        reason = "Không có đoạn phù hợp."
                except (
                    ImportError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                ):
                    keys = []
                    reason = "Không nạp được mô hình hoặc chỉ mục cục bộ."
            else:
                reason = "Thiếu kết quả từ bước truy xuất trước."
            methods.append(
                {
                    "name": name,
                    "ms": round((perf_counter() - started) * 1000, 2),
                    "hits": results,
                    "reason": reason,
                }
            )
            return keys

        lexical = run(NAMES[1], lambda: self.bm25_rank(query))
        dense = run(NAMES[2], lambda: self.dense_rank(query))
        fused = run(NAMES[3], lambda: rrf(lexical, dense), bool(lexical and dense))
        run(NAMES[4], lambda: self.cross_rank(query, fused[:30]), bool(fused))
        note = NOTE + " Cross-Encoder chấm lại 30 ứng viên đầu của RRF."
        if self.dense is not None and self.dense.indexed != self.docs.keys():
            note += " Chỉ mục LoRA chưa bao phủ toàn bộ kho, không so trực tiếp trên văn bản bổ sung."
        return {"methods": methods, "note": note}
