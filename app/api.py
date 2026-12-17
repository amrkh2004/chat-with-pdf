"""
api.py
FastAPI: رفع PDF، والسؤال عنه.

التشغيل (من الفولدر الرئيسي):
    python -m uvicorn app.api:app --port 8000
"""
import os
import json
import logging
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.chunking import Chunk, chunk_pages
from app.embeddings import Embedder
from app.ingest import load_pdf
from app.llm import get_llm
from app.rag import RAGPipeline
from app.store import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chat-with-pdf")

DOCS_DIR = Path("storage/docs")
MAX_UPLOAD_MB = 20
# وضع البحث: hybrid (بالمعنى + بالكلمات) أو dense (بالمعنى بس). الافتراضي hybrid.
HYBRID = os.getenv("RETRIEVAL", "hybrid").lower() == "hybrid"
# الحاجات اللي بتتحمّل مرة واحدة وقت تشغيل السيرفر
state: dict = {"docs": {}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("بيتحمّل موديل الـ Embeddings...")
    state["embedder"] = Embedder()
    state["llm"] = get_llm()

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for folder in DOCS_DIR.iterdir():
        if (folder / "index.faiss").exists() and (folder / "meta.json").exists():
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            state["docs"][folder.name] = {"store": VectorStore.load(folder), "meta": meta}
    logger.info("جاهز. عدد الملفات المحفوظة: %d", len(state["docs"]))
    logger.info("وضع البحث: %s", "hybrid" if HYBRID else "dense")
    yield


app = FastAPI(title="Chat with PDF", lifespan=lifespan)


# ---------------------------------------------------------------
# الـ Schemas (شكل الطلبات والردود)
# ---------------------------------------------------------------
class DocumentOut(BaseModel):
    doc_id: str
    filename: str
    pages: int    # عدد الصفحات اللي فيها نص
    chunks: int


class AskRequest(BaseModel):
    doc_id: str
    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)


class SourceOut(BaseModel):
    n: int         # نفس الرقم [n] اللي في الإجابة
    chunk_id: int
    pages: str
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    found: bool
    sources: list[SourceOut]


def _pages(chunk: Chunk) -> str:
    if chunk.page_start == chunk.page_end:
        return str(chunk.page_start)
    return f"{chunk.page_start}-{chunk.page_end}"


# ---------------------------------------------------------------
# الـ Endpoints
# (def عادية مش async، لأن شغلنا ثقيل وبيتنفذ في threads جانبية)
# ---------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "documents": len(state["docs"])}


@app.get("/documents", response_model=list[DocumentOut])
def list_documents():
    return [d["meta"] for d in state["docs"].values()]


@app.post("/documents", response_model=DocumentOut)
def upload_document(file: UploadFile = File(...)):
    limit = MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"الملف أكبر من {MAX_UPLOAD_MB} ميجا")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "الملف ده مش PDF")

    # PyMuPDF بيقرأ من مسار ملف، فنكتب الـ PDF في ملف مؤقت ونمسحه بعد القراءة
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    try:
        tmp.write(data)
        tmp.close()
        try:
            pages = load_pdf(tmp.name)
        except ValueError as e:  # PDF ممسوح ضوئياً (من غير نص)
            raise HTTPException(422, str(e))
        except Exception:
            logger.exception("فشل قراءة الـ PDF")
            raise HTTPException(400, "مقدرتش أقرا الملف ده. ممكن يكون تالف.")
    finally:
        Path(tmp.name).unlink(missing_ok=True)

    chunks = chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "مفيش نص في الملف بعد التنضيف")

    vectors = state["embedder"].embed_passages([c.text for c in chunks])
    store = VectorStore(vectors.shape[1])
    store.add(chunks, vectors)

    doc_id = uuid.uuid4().hex[:12]
    meta = {
        "doc_id": doc_id,
        "filename": file.filename or "document.pdf",
        "pages": len(pages),
        "chunks": len(chunks),
    }
    folder = DOCS_DIR / doc_id
    store.save(folder)
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    state["docs"][doc_id] = {"store": store, "meta": meta}

    logger.info("اترفع ملف: %s | %d Chunk", meta["filename"], len(chunks))
    return meta


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    doc = state["docs"].get(req.doc_id)
    if doc is None:
        raise HTTPException(404, "الملف ده مش موجود. ارفعه الأول.")

    pipeline = RAGPipeline(
        doc["store"], state["embedder"], state["llm"], top_k=req.top_k, hybrid=HYBRID
    )
    try:
        answer = pipeline.ask(req.question)
    except Exception:
        logger.exception("فشل في الـ RAG أو الـ LLM")
        raise HTTPException(502, "حصلت مشكلة في الاتصال بالـ LLM. جرّب تاني بعد شوية.")

    sources = [
        SourceOut(
            n=n,
            chunk_id=chunk.id,
            pages=_pages(chunk),
            score=round(score, 3),
            snippet=chunk.text[:300],
        )
        for n, (chunk, score) in enumerate(answer.sources, start=1)
    ]
    return AskResponse(answer=answer.text, found=answer.found, sources=sources)