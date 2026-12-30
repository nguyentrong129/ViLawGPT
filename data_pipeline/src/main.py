
from pathlib import Path
import os
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

import torch

from src.loader import *
from src.index_builder import *
from src.retriever import FaissRetriever
from src.generator import QwenGenerator
from src.pipeline import RagPipeline
from src.submit import run_submission

from src.prompts import PROMPT_TEMPLATE


BASE = os.getenv("VILAW_DATA", str(Path(__file__).resolve().parents[1] / "data"))
OUT = os.getenv("VILAW_OUT", str(Path(__file__).resolve().parents[2] / "local_runs"))


def main():
    Path(OUT).mkdir(parents=True, exist_ok=True)

    articles = load_articles(BASE)
    catalog = load_catalog(BASE)
    questions = load_questions(BASE)

    catalog_map = build_catalog_map(
        catalog
    )

    model = SentenceTransformer(
        "intfloat/multilingual-e5-base"
    )

    clean_keys, clean_texts, passages = prepare_chunks(
        articles
    )

    embeddings = build_embeddings(
        model=model,
        passages=passages,
        backup_file=f"{OUT}/embeddings_backup.npy",
        done_idx_file=f"{OUT}/embeddings_done_idx.txt"
    )

    index, clean_keys = load_or_build_index(
        embeddings=embeddings,
        clean_keys=clean_keys,
        index_file=f"{OUT}/vilaw_index.faiss",
        keys_file=f"{OUT}/vilaw_keys.json"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",
        trust_remote_code=True
    )

    llm = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    retriever = FaissRetriever(
        model=model,
        index=index,
        clean_keys=clean_keys,
        articles=articles
    )

    generator = QwenGenerator(
        model=llm,
        tokenizer=tokenizer
    )

    pipeline = RagPipeline(
        retriever=retriever,
        generator=generator
    )

    run_submission(
        questions=questions,
        pipeline=pipeline,
        catalog_map=catalog_map,
        output_file=f"{OUT}/results.json"
    )


if __name__ == "__main__":
    main()
