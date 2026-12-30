import json

from src.output_builder import build_output


def run_submission(
    questions,
    pipeline,
    catalog_map,
    output_file
):

    try:
        with open(output_file, "r", encoding="utf-8") as f:
            results = json.load(f)
        done_ids = {r["id"] for r in results}
        print(f"Tiếp tục từ {len(done_ids)} câu")
    except FileNotFoundError:
        results = []
        done_ids = set()
        print("Bắt đầu từ đầu")

    remaining = [q for q in questions if q["id"] not in done_ids]

    for i, q in enumerate(remaining):

        result = pipeline.answer(
            q["question"]
        )

        item = build_output(
            q_id=q["id"],
            question=q["question"],
            answer_text=result["answer"],
            source_keys=result["sources"],
            catalog_map=catalog_map
        )

        results.append(item)

        if (i + 1) % 10 == 0:

            with open(
                output_file,
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(
                    results,
                    f,
                    ensure_ascii=False,
                    indent=2
                )

            print(
                f"[{len(results)}/{len(questions)}]"
            )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2
        )

    return results
