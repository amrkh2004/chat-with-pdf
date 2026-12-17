"""
run_eval.py
تقييم الـ Retrieval والـ Generation على أكتر من ملف.

الأسئلة بتتقرا من eval/questions.json (التقرير) و eval/questions_v2.json (الورقة والدستور).
كل سؤال ليه حقل "doc" بيحدد الملف، ولو مفيش بيتعامل معاه على إنه "report".

الاستخدام (من الفولدر الرئيسي):
    python -m eval.run_eval --tag "baseline"
    python -m eval.run_eval --docs paper constitution --tag "new docs only"
    python -m eval.run_eval --retrieval-only --tag "ret only"
    python -m eval.run_eval --hybrid --tag "hybrid"
    python -m eval.run_eval --chunk-size 550 --overlap 100 --tag "chunk550"
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

from app.chunking import chunk_pages
from app.embeddings import Embedder
from app.ingest import load_pdf
from app.rag import RAGPipeline
from app.store import VectorStore

# اسم الملف في الأسئلة  ->  مكانه الفعلي (بنفس الأسماء اللي في فولدر data)
DOCS = {
    "report": "data/worldbank_2026_ar.pdf",
    "paper": "data/arxiv_bm25_to_crag.pdf",
    "constitution": "data/egypt_constitution_2019_ar_v2.pdf",
}
QUESTION_FILES = [Path("eval/questions.json"), Path("eval/questions_v2.json")]
REPORT_FILE = Path("eval/eval_report.txt")
LOG_FILE = Path("eval/results_log.csv")
LOG_FIELDS = [
    "time", "tag", "doc", "setup", "chunks", "top_k", "n_answerable", "gold_missing",
    "hit1", "hit3", "hit5", "mrr", "correct", "cited", "lang", "refusal",
]
ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


# ---------------------------------------------------------------
# دوال مساعدة للفحص
# ---------------------------------------------------------------
def norm(text: str) -> str:
    """نوحّد الأرقام العربية الهندية للأرقام العادية قبل المقارنة."""
    return text.translate(ARABIC_INDIC)


def group_in(group, text: str) -> bool:
    """
    group إما نص واحد أو قايمة بدائل (أي واحد منهم كفاية).
    بنستخدم البدائل عشان الأرقام ممكن تتكتب بالحروف ("ست سنوات") أو بالأرقام ("6 سنوات")
    أو بالإنجليزي ("six years").
    """
    alternatives = [group] if isinstance(group, str) else group
    haystack = norm(text).lower()
    return any(norm(a).lower() in haystack for a in alternatives)


def is_mostly_arabic(text: str, threshold: float = 0.3) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum("\u0600" <= c <= "\u06FF" for c in letters) / len(letters) > threshold


def cited_numbers(text: str) -> set[int]:
    return {
        int(n)
        for group in re.findall(r"\[([\d\s,،]+)\]", text)
        for n in re.findall(r"\d+", group)
    }


def retrieval_rank(store: VectorStore, embedder: Embedder, question: str, gold: str, hybrid: bool = False):
    """
    ترتيب أول Chunk فيه عبارة gold (1 = الأول). None لو مفيش Chunk فيه العبارة أصلاً.
    في الوضع الهجين، لو الـ Chunk الصح خرج برة قايمة الدمج بنعتبره في آخر الترتيب.
    """
    gold_ids = {c.id for c in store.chunks if gold in c.text}
    if not gold_ids:
        return None, gold_ids
    query_vector = embedder.embed_query(question)
    if hybrid:
        ranking = store.search_hybrid(query_vector, question, k=len(store.chunks))
    else:
        ranking = store.search(query_vector, k=len(store.chunks))
    for rank, (chunk, _) in enumerate(ranking, start=1):
        if chunk.id in gold_ids:
            return rank, gold_ids
    return len(store.chunks) + 1, gold_ids


def build_store(embedder: Embedder, pdf: str, chunk_size: int, overlap: int) -> VectorStore:
    chunks = chunk_pages(load_pdf(pdf), max_chars=chunk_size, overlap_chars=overlap)
    vectors = embedder.embed_passages([c.text for c in chunks])
    store = VectorStore(vectors.shape[1])
    store.add(chunks, vectors)
    return store


class Stats:
    """نتايج ملف واحد (أو كل الملفات مع بعض)."""

    def __init__(self) -> None:
        self.ranks: dict[str, int] = {}
        self.missing_gold: list[str] = []
        self.correct: list[bool] = []
        self.cited: list[bool] = []
        self.lang: list[bool] = []
        self.refusal: list[bool] = []
        self.failures: list[str] = []
        self.n_unanswerable = 0
        self.chunks = 0

    def retrieval(self) -> dict:
        n = len(self.ranks)
        if not n:
            return {"hit1": 0.0, "hit3": 0.0, "hit5": 0.0, "mrr": 0.0}
        r = list(self.ranks.values())
        return {
            "hit1": sum(x <= 1 for x in r) / n,
            "hit3": sum(x <= 3 for x in r) / n,
            "hit5": sum(x <= 5 for x in r) / n,
            "mrr": sum(1 / x for x in r) / n,
        }

    def merge(self, other: "Stats") -> None:
        self.ranks.update(other.ranks)
        self.missing_gold += other.missing_gold
        self.correct += other.correct
        self.cited += other.cited
        self.lang += other.lang
        self.refusal += other.refusal
        self.failures += other.failures
        self.n_unanswerable += other.n_unanswerable
        self.chunks += other.chunks


def frac(flags: list[bool]) -> str:
    return f"{sum(flags)}/{len(flags)}" if flags else "-"


def rate(flags: list[bool]):
    return round(sum(flags) / len(flags), 2) if flags else ""


def print_summary(title: str, st: Stats, with_generation: bool) -> None:
    ret = st.retrieval()
    print(f"\n== {title}: {len(st.ranks) + len(st.missing_gold)} أسئلة بإجابة + "
          f"{st.n_unanswerable} من غير إجابة | {st.chunks} Chunk")
    if st.missing_gold:
        print("   gold مش موجودة في أي Chunk:", ", ".join(st.missing_gold))
    print(f"   Hit@1 {ret['hit1']:.2f} | Hit@3 {ret['hit3']:.2f} | Hit@5 {ret['hit5']:.2f} | MRR {ret['mrr']:.2f}")
    if with_generation:
        print(f"   صحيحة {frac(st.correct)} | استشهاد {frac(st.cited)} | لغة {frac(st.lang)} | رفض {frac(st.refusal)}")
        print("   أسئلة فيها مشكلة:", ", ".join(st.failures) or "لا يوجد")


def log_row(tag: str, doc: str, setup: str, top_k: int, st: Stats, with_generation: bool) -> dict:
    ret = st.retrieval()
    return {
        "time": time.strftime("%Y-%m-%d %H:%M"),
        "tag": tag,
        "doc": doc,
        "setup": setup,
        "chunks": st.chunks,
        "top_k": top_k,
        "n_answerable": len(st.ranks),
        "gold_missing": len(st.missing_gold),
        "hit1": round(ret["hit1"], 2),
        "hit3": round(ret["hit3"], 2),
        "hit5": round(ret["hit5"], 2),
        "mrr": round(ret["mrr"], 2),
        "correct": rate(st.correct) if with_generation else "",
        "cited": rate(st.cited) if with_generation else "",
        "lang": rate(st.lang) if with_generation else "",
        "refusal": rate(st.refusal) if with_generation else "",
    }


def write_log(rows: list[dict]) -> None:
    # لو الملف القديم بنفس الشكل القديم (من غير عمود doc) نحفظه باسم تاني ونبدأ ملف جديد
    if LOG_FILE.exists():
        with open(LOG_FILE, encoding="utf-8") as f:
            header = f.readline().strip()
        if header != ",".join(LOG_FIELDS):
            LOG_FILE.replace(LOG_FILE.with_name("results_log_v1.csv"))
    is_new = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------
# التشغيل
# ---------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--docs", nargs="+", choices=list(DOCS), help="ملفات معينة بس")
    parser.add_argument("--hybrid", action="store_true", help="بحث هجين: بالمعنى + بالكلمات (BM25)")
    parser.add_argument("--tag", default="", help="اسم قصير بالإنجليزي للتجربة")
    args = parser.parse_args()

    questions: list[dict] = []
    for path in QUESTION_FILES:
        if path.exists():
            questions += json.loads(path.read_text(encoding="utf-8"))
    if not questions:
        raise SystemExit("مفيش ملفات أسئلة في eval/")
    wanted = set(args.docs) if args.docs else set(DOCS)
    questions = [q for q in questions if q.get("doc", "report") in wanted]

    embedder = Embedder()
    setup = f"{args.chunk_size}/{args.overlap}" + ("+hybrid" if args.hybrid else "")
    with_generation = not args.retrieval_only
    pipeline_cls = None
    llm = None
    if with_generation:
        from app.llm import get_llm

        llm = get_llm()
        pipeline_cls = RAGPipeline

    stores: dict[str, VectorStore] = {}
    stats: dict[str, Stats] = {}
    lines: list[str] = []
    consecutive_failures = 0  # لو الـ LLM وقع 3 مرات ورا بعض نوقف بدل ما نكمّل على الفاضي

    for doc in DOCS:
        doc_questions = [q for q in questions if q.get("doc", "report") == doc]
        if not doc_questions:
            continue
        pdf = DOCS[doc]
        if not Path(pdf).exists():
            print(f"تخطّي '{doc}': الملف {pdf} مش موجود في فولدر data")
            continue

        store = build_store(embedder, pdf, args.chunk_size, args.overlap)
        stores[doc] = store
        st = stats[doc] = Stats()
        st.chunks = len(store.chunks)
        pipeline = (
            pipeline_cls(store, embedder, llm, top_k=args.top_k, hybrid=args.hybrid)
            if pipeline_cls else None
        )
        print(f"[{doc}] {len(store.chunks)} Chunk | {len(doc_questions)} سؤال", flush=True)

        for q in doc_questions:
            qid = q["id"]
            lines.append(f"\n[{qid}] ({doc}) {q['question']}")

            # ---------- Retrieval ----------
            missing = False
            if q["answerable"]:
                rank, gold_ids = retrieval_rank(store, embedder, q["question"], q["gold"], args.hybrid)
                if not gold_ids:
                    missing = True
                    st.missing_gold.append(qid)
                    lines.append(f"  retrieval: عبارة gold '{q['gold']}' مش موجودة في أي Chunk")
                else:
                    st.ranks[qid] = rank
                    lines.append(f"  retrieval: rank={rank} | gold chunks={sorted(gold_ids)}")
            else:
                st.n_unanswerable += 1

            if pipeline is None:
                continue

            # ---------- Generation ----------
            try:
                ans = pipeline.ask(q["question"])
            except Exception as e:
                msg = f"{type(e).__name__}: {str(e)[:200]}"
                lines.append(f"  فشل الطلب: {msg}")
                st.failures.append(qid)
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
                    raise SystemExit(
                        "وقفت بعد 3 أخطاء متتالية من الـ LLM، ومحدّثتش results_log.csv.\n"
                        f"آخر خطأ: {msg}\n"
                        "(لو الخطأ 401 يبقى المفتاح غلط. ولو 429 أو 503 استنى دقيقة وجرّب تاني.)"
                    )
                continue
            consecutive_failures = 0
            lines.append(f"  found={ans.found}\n  answer: {ans.text}")

            if q["answerable"]:
                if missing:  # مفيش gold، فمش هنحكم على الإجابة
                    continue
                correct = ans.found and all(group_in(g, ans.text) for g in q["expect"])
                cited_texts = [
                    ans.retrieved[n - 1][0].text
                    for n in cited_numbers(ans.text)
                    if 1 <= n <= len(ans.retrieved)
                ]
                cited_ok = bool(cited_texts) and all(
                    any(group_in(g, t) for t in cited_texts) for g in q["expect"]
                )
                lang_ok = is_mostly_arabic(ans.text) == is_mostly_arabic(q["question"])
                st.correct.append(correct)
                st.cited.append(cited_ok)
                st.lang.append(lang_ok)
                lines.append(f"  correct={correct} | cited_ok={cited_ok} | lang_ok={lang_ok}")
                if not (correct and cited_ok and lang_ok):
                    st.failures.append(qid)
            else:
                refused = not ans.found
                st.refusal.append(refused)
                lines.append(f"  refused={refused}")
                if not refused:
                    st.failures.append(qid)

            time.sleep(6)  # نهدّي الإيقاع عشان حد الطلبات في الدقيقة

    if not stats:
        raise SystemExit("مفيش ملفات اتقيّمت. اتأكد من أسماء الملفات في فولدر data.")

    # ---------- الملخص ----------
    total = Stats()
    rows = []
    for doc, st in stats.items():
        print_summary(doc, st, with_generation)
        rows.append(log_row(args.tag, doc, setup, args.top_k, st, with_generation))
        total.merge(st)
    if len(stats) > 1:
        print_summary("ALL", total, with_generation)
        rows.append(log_row(args.tag, "ALL", setup, args.top_k, total, with_generation))

    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    write_log(rows)
    print(f"\nالتفاصيل في {REPORT_FILE} | النتايج اتسجّلت في {LOG_FILE}")


if __name__ == "__main__":
    main()