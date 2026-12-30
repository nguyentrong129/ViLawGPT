
import json
import re


def load_articles(base_path):

    with open(
        f"{base_path}/articles.json",
        encoding="utf-8"
    ) as f:
        articles = json.load(f)

    return articles


def load_catalog(base_path):

    with open(
        f"{base_path}/catalog.json",
        encoding="utf-8"
    ) as f:
        catalog = json.load(f)

    return catalog


def load_questions(base_path):

    with open(
        f"{base_path}/test_queries.json",
        encoding="utf-8"
    ) as f:
        questions = json.load(f)

    return questions


def build_catalog_map(catalog):

    catalog_map = {}

    for item in catalog:

        loai = item["loai_van_ban"]
        so = item["so_hieu"]
        ten = item["ten_van_ban"]

        ten_clean = re.sub(
            r"\s+số\s+\S+$",
            "",
            ten
        ).strip()

        catalog_map[str(item["id"])] = {
            "law_id": so,
            "law_title": f"{loai} {so} {ten_clean}"
        }

    return catalog_map
