"""
store.py
تخزين الـ Vectors في FAISS والبحث فيها، مع حفظ وتحميل الـ Index.
"""

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from app.chunking import Chunk


class VectorStore:
    def __init__(self, dim: int):
        # IndexFlatIP = بحث دقيق بالـ Inner Product.
        # الـ Vectors متطبّعة، فالـ Inner Product = Cosine Similarity.
        self.index = faiss.IndexFlatIP(dim)
        # Vector رقم i في الـ Index يقابل self.chunks[i]
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        vectors = np.ascontiguousarray(vectors, dtype="float32")  # FAISS بيشتغل float32 بس
        if len(chunks) != len(vectors):
            raise ValueError("عدد الـ Chunks لازم يساوي عدد الـ Vectors")
        if vectors.shape[1] != self.index.d:
            raise ValueError(f"بُعد الـ Vectors {vectors.shape[1]} مش مطابق للـ Index {self.index.d}")
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        """يرجّع أفضل k Chunks مع الـ Score بتاعهم، مرتبين من الأعلى للأقل."""
        if not self.chunks:
            return []
        k = min(k, len(self.chunks))
        query = np.ascontiguousarray(query_vector, dtype="float32").reshape(1, -1)
        scores, ids = self.index.search(query, k)
        return [
            (self.chunks[i], float(score))
            for score, i in zip(scores[0], ids[0])
            if i != -1  # -1 معناها مفيش نتيجة
        ]

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        with open(folder / "chunks.json", "w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self.chunks], f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, folder: str | Path) -> "VectorStore":
        folder = Path(folder)
        index = faiss.read_index(str(folder / "index.faiss"))
        store = cls(index.d)
        store.index = index
        with open(folder / "chunks.json", encoding="utf-8") as f:
            store.chunks = [Chunk(**d) for d in json.load(f)]
        return store