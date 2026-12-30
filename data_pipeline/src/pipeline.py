from src.config import TOP_K, MAX_DOC_CHARS, MAX_NEW_TOKENS
from src.prompts import PROMPT_TEMPLATE


class RagPipeline:

    def __init__(self, retriever, generator):
        self.retriever = retriever
        self.generator = generator

    def answer(self, question, top_k=TOP_K):
        chunks = self.retriever.retrieve(question, top_k=top_k)

        context = "\n\n".join(
            f"[{c['key']}]\n{c['text'][:MAX_DOC_CHARS]}"
            for c in chunks
        )

        prompt = PROMPT_TEMPLATE.format(
            context=context,
            question=question,
        )

        response = self.generator.generate(
            prompt,
            max_new_tokens=MAX_NEW_TOKENS,
        )

        return {
            "question": question,
            "answer":   response,
            "sources":  [c["key"] for c in chunks],
        }
