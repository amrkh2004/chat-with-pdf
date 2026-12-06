"""
run_eval.py
تقييم الـ Retrieval والـ Generation على eval/questions.json.

الاستخدام (من الفولدر الرئيسي):
    python -m eval.run_eval --tag "baseline"
    python -m eval.run_eval --retrieval-only --tag "ret only"
    python -m eval.run_eval --pdf "data\\file.pdf" --chunk-size 550 --overlap 100 --tag "chunk 550"
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

from app.embeddings import Embedder
from app.rag import RAGPipeline
from app.store import VectorStore

INDEX_DIR = "storage/test_index"
QUESTIONS_FILE = Path("eval/questions.json")
REPORT_FILE = Path("eval/eval_report.txt")
LOG_FILE = Path("eval/results_log.csv")
ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def norm(text: str) -> str:
    """نوحّد الأرقام العربية الهندية للأرقام العادية قبل المقارنة."""
    return text.translate(ARABIC_INDIC)


def is_mostly_arabic(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum("\u0600" <= c <= "\u06FF" for c in letters) / len(letters) > 0.5


def retrieval_rank(store: VectorStore, embedder: Embedder, question: str, gold: str):
    """ترتيب أول Chunk فيه عبارة gold (1 = الأول). None لو مفيش Chunk فيه العبارة."""
    gold_ids = {c.id for c in store.chunks if gold in c.text}
    if not gold_ids:
        return None, gold_ids
    ranking = store.search(embedder.embed_query(question), k=len(store.chunks))
    for rank, (chunk, _) in enumerate(ranking, start=1):
        if chunk.id in gold_ids:
            return rank, gold_ids
    return None, gold_ids


def rate(flags: list[bool]):
    return round(sum(flags) / len(flags), 2) if flags else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--pdf", help="لو اتحدد: نبني Index جديد في الذاكرة من الـ PDF ده")
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--tag", default="", help="اسم قصير بالإنجليزي للتجربة")
    args = parser.parse_args()

    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    embedder = Embedder()

    if args.pdf:
        from app.chunking import chunk_pages
        from app.ingest import load_pdf

        chunks = chunk_pages(
            load_pdf(args.pdf), max_chars=args.chunk_size, overlap_chars=args.overlap
        )
        vectors = embedder.embed_passages([c.text for c in chunks])
        store = VectorStore(vectors.shape[1])
        store.add(chunks, vectors)
        setup = f"{args.chunk_size}/{args.overlap}"
    else:
        store = VectorStore.load(INDEX_DIR)
        setup = "stored"
    print(f"عدد الـ Chunks: {len(store.chunks)} | الإعداد: {setup}")

    pipeline = None
    if not args.retrieval_only:
        from app.llm import get_llm

        pipeline = RAGPipeline(store, embedder, get_llm(), top_k=args.top_k)

    ranks: dict[str, int] = {}
    missing_gold: list[str] = []
    gen = {"correct": [], "cited": [], "lang": [], "refusal": []}
    failures: list[str] = []
    lines: list[str] = []

    for q in questions:
        qid = q["id"]
        lines.append(f"\n[{qid}] {q['question']}")

        # ---------- Retrieval ----------
        if q["answerable"]:
            rank, gold_ids = retrieval_rank(store, embedder, q["question"], q["gold"])
            if not gold_ids:
                missing_gold.append(qid)
                lines.append(f"  retrieval: عبارة gold '{q['gold']}' مش موجودة في أي Chunk")
            else:
                ranks[qid] = rank
                lines.append(f"  retrieval: rank={rank} | gold chunks={sorted(gold_ids)}")

        if pipeline is None:
            continue

        # ---------- Generation ----------
        try:
            ans = pipeline.ask(q["question"])
        except Exception as e:
            lines.append(f"  فشل الطلب: {type(e).__name__}: {str(e)[:200]}")
            failures.append(qid)
            continue
        lines.append(f"  found={ans.found}\n  answer: {ans.text}")

        if q["answerable"]:
            if qid in missing_gold:  # مفيش gold، فمش هنحكم على الإجابة
                continue
            text = norm(ans.text)
            correct = ans.found and all(tok in text for tok in q["expect"])
            cited_nums = {
                int(n)
                for group in re.findall(r"\[([\d\s,،]+)\]", ans.text)
                for n in re.findall(r"\d+", group)
            }
            cited_texts = [
                norm(ans.retrieved[n - 1][0].text)
                for n in cited_nums
                if 1 <= n <= len(ans.retrieved)
            ]
            cited_ok = bool(cited_texts) and all(
                any(tok in t for t in cited_texts) for tok in q["expect"]
            )
            lang_ok = is_mostly_arabic(ans.text) == is_mostly_arabic(q["question"])
            gen["correct"].append(correct)
            gen["cited"].append(cited_ok)
            gen["lang"].append(lang_ok)
            lines.append(f"  correct={correct} | cited_ok={cited_ok} | lang_ok={lang_ok}")
            if not (correct and cited_ok and lang_ok):
                failures.append(qid)
        else:
            refused = not ans.found
            gen["refusal"].append(refused)
            lines.append(f"  refused={refused}")
            if not refused:
                failures.append(qid)

        time.sleep(6)  # نهدّي الإيقاع عشان حد الطلبات في الدقيقة

    # ---------- الملخص ----------
    n = len(ranks)
    hit = {k: (sum(1 for r in ranks.values() if r <= k) / n if n else 0.0) for k in (1, 3, 5)}
    mrr = sum(1 / r for r in ranks.values()) / n if n else 0.0

    print(f"\nأسئلة بإجابة: {n + len(missing_gold)} | أسئلة من غير إجابة: "
          f"{sum(not q['answerable'] for q in questions)}")
    if missing_gold:
        print("gold مش موجودة في أي Chunk:", ", ".join(missing_gold))
    print(f"Hit@1: {hit[1]:.2f} | Hit@3: {hit[3]:.2f} | Hit@5: {hit[5]:.2f} | MRR: {mrr:.2f}")
    if pipeline is not None:
        def frac(flags):
            return f"{sum(flags)}/{len(flags)}" if flags else "-"
        print(f"إجابة صحيحة: {frac(gen['correct'])} | استشهاد سليم: {frac(gen['cited'])} "
              f"| لغة صحيحة: {frac(gen['lang'])} | رفض صحيح: {frac(gen['refusal'])}")
        print("أسئلة فيها مشكلة:", ", ".join(failures) or "لا يوجد")

    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"التفاصيل في {REPORT_FILE}")

    # ---------- تسجيل التجربة ----------
    row = {
        "time": time.strftime("%Y-%m-%d %H:%M"),
        "tag": args.tag,
        "setup": setup,
        "chunks": len(store.chunks),
        "top_k": args.top_k,
        "n_answerable": n,
        "gold_missing": len(missing_gold),
        "hit1": round(hit[1], 2),
        "hit3": round(hit[3], 2),
        "hit5": round(hit[5], 2),
        "mrr": round(mrr, 2),
        "correct": rate(gen["correct"]),
        "cited": rate(gen["cited"]),
        "lang": rate(gen["lang"]),
        "refusal": rate(gen["refusal"]),
    }
    is_new = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    print(f"اتسجّلت التجربة في {LOG_FILE}")


if __name__ == "__main__":
    main()