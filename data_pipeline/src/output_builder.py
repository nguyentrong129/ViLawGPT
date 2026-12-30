
def build_output(q_id, question, answer_text, source_keys, catalog_map):

    relevant_docs = []
    relevant_articles = []
    seen_docs = set()
    seen_articles = set()

    for key in source_keys:

        parts = key.rsplit("_", 1)

        if len(parts) != 2:
            continue

        doc_id, dieu = parts

        meta = catalog_map.get(doc_id)

        if not meta:
            continue

        ...

        law_id = meta["law_id"]
        law_title = meta["law_title"]

        doc_str = f"{law_id}|{law_title}"

        if doc_str not in seen_docs:
            relevant_docs.append(doc_str)
            seen_docs.add(doc_str)

        article_str = f"{law_id}|{law_title}|Điều {dieu}"

        if article_str not in seen_articles:
            relevant_articles.append(article_str)
            seen_articles.add(article_str)

    return {
        "id": q_id,
        "question": question,
        "answer": answer_text,
        "relevant_docs": relevant_docs,
        "relevant_articles": relevant_articles,
    }
