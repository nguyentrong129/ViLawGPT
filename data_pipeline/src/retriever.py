
class FaissRetriever:

    def __init__(
        self,
        model,
        index,
        clean_keys,
        articles
    ):
        self.model = model
        self.index = index
        self.clean_keys = clean_keys
        self.articles = articles

    def retrieve(
        self,
        query,
        top_k=5
    ):
        import numpy as np

        q_vec = self.model.encode(
            ["query: " + query],
            normalize_embeddings=True
        ).astype(np.float32)

        scores, indices = self.index.search(
            q_vec,
            top_k
        )

        return [
            {
                "key": self.clean_keys[i],
                "score": float(s),
                "text": self.articles.get(
                    self.clean_keys[i],
                    ""
                )
            }
            for s, i in zip(scores[0], indices[0])
        ]
