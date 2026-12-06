"""
embeddings.py
تحويل النصوص لـ Vectors باستخدام موديل multilingual-e5-small.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model = SentenceTransformer(model_name)

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """للـ Chunks: بنضيف 'passage: ' زي ما موديل e5 محتاج."""
        return self.model.encode(
            [f"passage: {t}" for t in texts],
            batch_size=batch_size,
            normalize_embeddings=True,  # بعدها Dot Product = Cosine Similarity
            show_progress_bar=True,
        )

    def embed_query(self, query: str) -> np.ndarray:
        """للسؤال: بنضيف 'query: '."""
        return self.model.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
        )[0]