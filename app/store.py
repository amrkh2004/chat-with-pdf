"""
store.py
تخزين الـ Vectors في FAISS والبحث فيها (بالمعنى، أو بالمعنى + الكلمات)، مع حفظ وتحميل الـ Index.
"""

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from app.bm25 import BM25
from app.chunking import Chunk

HYBRID_POOL = 20   # كل طريقة بحث بتجيب أفضل 20، وبعدين بنجمع
RRF_K = 60         # ثابت معادلة Reciprocal Rank Fusion (القيمة الشائعة)


class VectorStore:
    def __init__(self, dim: int):
        # IndexFlatIP = بحث دقيق بالـ Inner Product.
        # الـ Vectors متطبّعة، فالـ Inner Product = Cosine Similarity.
        self.index = faiss.IndexFlatIP(dim)
        # Vector رقم i في الـ Index يقابل self.chunks[i]
        self.chunks: list[Chunk] = []
        self._bm25: BM25 | None = None  # بيتبني أول مرة نحتاجه (البحث الهجين)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        vectors = np.ascontiguousarray(vectors, dtype="float32")  # FAISS بيشتغل float32 بس
        if len(chunks) != len(vectors):
            raise ValueError("عدد الـ Chunks لازم يساوي عدد الـ Vectors")
        if vectors.shape[1] != self.index.d:
            raise ValueError(f"بُعد الـ Vectors {vectors.shape[1]} مش مطابق للـ Index {self.index.d}")
        self.index.add(vectors)
        self.chunks.extend(chunks)
        self._bm25 = None

    def _dense_positions(self, query_vector: np.ndarray, k: int) -> list[int]:
        query = np.ascontiguousarray(query_vector, dtype="float32").reshape(1, -1)
        _, ids = self.index.search(query, k)
        return [int(i) for i in ids[0] if i != -1]

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        """بحث بالمعنى بس. بيرجّع أفضل k Chunks مع الـ Score، مرتبين من الأعلى للأقل."""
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

    def search_hybrid(
        self,
        query_vector: np.ndarray,
        query_text: str,
        k: int = 5,
        pool: int = HYBRID_POOL,
        rrf_k: int = RRF_K,
    ) -> list[tuple[Chunk, float]]:
        """
        بحث هجين: البحث بالمعنى (FAISS) + البحث بالكلمات (BM25)، ودمج الترتيبين بـ RRF.
        كل Chunk سكوره = مجموع 1 / (rrf_k + ترتيبه) في كل قايمة ظهر فيها.
        السكور الراجع هو سكور الدمج (حوالي 0.03 للأول)، مش Cosine Similarity.
        """
        if not self.chunks:
            return []
        if self._bm25 is None:
            self._bm25 = BM25([c.text for c in self.chunks])

        pool = min(pool, len(self.chunks))
        dense = self._dense_positions(query_vector, pool)
        sparse = [pos for pos, _ in self._bm25.search(query_text, k=pool)]

        fused: dict[int, float] = {}
        for ranking in (dense, sparse):
            for rank, pos in enumerate(ranking, start=1):
                fused[pos] = fused.get(pos, 0.0) + 1.0 / (rrf_k + rank)

        best = sorted(fused.items(), key=lambda item: -item[1])[: min(k, len(fused))]
        return [(self.chunks[pos], score) for pos, score in best]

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