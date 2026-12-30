
import json
import faiss
import numpy as np
import os
import time


def prepare_chunks(articles):

    clean_keys = [
        k
        for k, v in articles.items()
        if v.strip()
    ]

    clean_texts = [
        articles[k].strip()
        for k in clean_keys
    ]

    passages = [
        "passage: " + t
        for t in clean_texts
    ]

    return (
        clean_keys,
        clean_texts,
        passages
    )


def build_embeddings(
    model,
    passages,
    backup_file,
    done_idx_file,
    batch_size=64,
    save_every=500
):

    if (
        os.path.exists(backup_file)
        and
        os.path.exists(done_idx_file)
    ):

        all_embeddings = np.load(
            backup_file
        )

        with open(done_idx_file) as f:
            start_idx = int(
                f.read().strip()
            )

        print(
            f"Resume {start_idx}/{len(passages)}"
        )

    else:

        dim = model.get_sentence_embedding_dimension()

        all_embeddings = np.zeros(
            (len(passages), dim),
            dtype=np.float32
        )

        start_idx = 0

    t0 = time.time()

    for i in range(
        start_idx,
        len(passages),
        batch_size
    ):

        batch = passages[
            i:i+batch_size
        ]

        vecs = model.encode(
            batch,
            normalize_embeddings=True
        )

        all_embeddings[
            i:i+len(batch)
        ] = vecs

        if (
            (i + batch_size)
            % save_every
            < batch_size
        ):

            np.save(
                backup_file,
                all_embeddings
            )

            with open(
                done_idx_file,
                "w"
            ) as f:
                f.write(
                    str(i + batch_size)
                )

    np.save(
        backup_file,
        all_embeddings
    )

    return all_embeddings


def load_or_build_index(
    embeddings,
    clean_keys,
    index_file,
    keys_file
):

    if os.path.exists(index_file):

        index = faiss.read_index(
            index_file
        )

        with open(
            keys_file,
            encoding="utf-8"
        ) as f:

            clean_keys = json.load(f)

        print(
            f"Load index: {index.ntotal}"
        )

    else:

        index = faiss.IndexFlatIP(
            embeddings.shape[1]
        )

        index.add(
            embeddings.astype(
                np.float32
            )
        )

        faiss.write_index(
            index,
            index_file
        )

        with open(
            keys_file,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                clean_keys,
                f,
                ensure_ascii=False
            )

    return (
        index,
        clean_keys
    )
