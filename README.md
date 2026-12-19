# Chat with PDF — Arabic & English RAG

Upload a PDF (Arabic, English, or mixed), ask questions about it, and get answers
**with citations and page numbers**. If the document does not contain the answer,
the system says so instead of making something up.

<p align="center"><img src="docs/screenshot.jpeg" width="800" alt="App screenshot"></p>

## Features
- Arabic + English PDFs, with Arabic-specific text cleanup (Unicode normalization, extraction-glitch fixes)
- Multilingual semantic search (`intfloat/multilingual-e5-small`), so you can ask in English about an Arabic document and vice versa
- Answers cite their sources as `[n]`, with page numbers and snippets in the UI
- Refuses to answer when the document has no answer (`[NOT_FOUND]` marker)
- Swappable LLM layer (Gemini free tier now; Claude API or a local model can be added by implementing one method)
- FastAPI backend, Streamlit UI, Docker Compose
- Reproducible evaluation harness (retrieval + generation metrics)

## Architecture
```mermaid
flowchart LR
  U[User] --> UI[Streamlit UI]
  UI -->|HTTP| API[FastAPI]
  API --> ING[PDF extraction + Arabic cleanup]
  ING --> CH[Sentence-aware chunking]
  CH --> EMB[multilingual-e5-small]
  EMB --> IDX[(FAISS index)]
  API -->|question| EMB
  IDX -->|top-k chunks| LLM[Gemini API]
  LLM --> API
```

## Quick start

**Docker**
```bash
cp .env.example .env        # then put your GEMINI_API_KEY in .env
docker compose up --build   # first build takes a while (PyTorch + embedding model)
```
Once running, open the UI at `http://localhost:8501` and the API docs at `http://localhost:8000/docs` on your own machine (these are local addresses, not public links).

> **Port already in use?** Set `API_PORT` and `UI_PORT` in your `.env` (for example `API_PORT=8001` and `UI_PORT=8502`), then run `docker compose up` again.

**Local**
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
cp .env.example .env
python -m uvicorn app.api:app --port 8000
python -m streamlit run ui/streamlit_app.py          # in a second terminal
```

A free Gemini API key is available from Google AI Studio. Note that free-tier content
may be used by Google to improve its products, so do not upload private documents.

## Evaluation
93 questions over 3 documents: a World Bank report (Arabic, 8 pages), an arXiv paper
(English, 11 pages) and the Egyptian constitution (Arabic, 54 pages). 77 are answerable
(including 8 cross-language questions) and 16 are not. Questions were written with the
help of an AI assistant while looking at the text, so they are easier than real user
questions. Several expected-answer lists (c05, c14, c17, c19 and others) were widened after
manually confirming that the model's answers were correct: the first versions missed Arabic
case endings (e.g. "خمسون" vs "خمسين") and phrasing like "six Gregorian years".

| Document | Retrieval | Hit@1 | Hit@3 | Hit@5 | MRR | Correct | Cited | Refusal |
|---|---|---|---|---|---|---|---|---|
| Report (35+8) | Dense | 0.80 | 0.94 | 0.94 | 0.86 | 33/35 | 34/35 | 8/8 |
| | **Hybrid** | 0.80 | 0.91 | **1.00** | 0.87 | **35/35** | **35/35** | 8/8 |
| Paper (20+4) | Dense | 0.65 | 0.90 | 0.95 | 0.78 | 19/20 | 19/20 | 4/4 |
| | **Hybrid** | **0.80** | **0.95** | 0.95 | **0.88** | 19/20 | 19/20 | 4/4 |
| Constitution (22+4) | Dense | 0.73 | 1.00 | 1.00 | 0.86 | 22/22 | 22/22 | 4/4 |
| | Hybrid | 0.77 | 1.00 | 1.00 | 0.86 | 22/22 | 22/22 | 4/4 |
| **All (77+16)** | Dense | 0.74 | 0.95 | 0.96 | 0.84 | 74/77 | 75/77 | 16/16 |
| | **Hybrid (default)** | **0.79** | 0.95 | **0.99** | **0.87** | **76/77** | 76/77 | 16/16 |

Each configuration was run once (the LLM is not fully deterministic) and the "All" row is
computed from per-document counts, so read differences of one or two questions as indicative.
Hybrid fixed the two report questions that dense search missed (an exact-code lookup and a chunk
diluted by references) without hurting refusals. The one remaining failure is an Arabic question
about the English paper: BM25 cannot help when the two languages share no words.

Run it: `python -m eval.run_eval --hybrid --tag "my-experiment"` (per-document results are appended
to `eval/results_log.csv`).

Scores shown next to sources in hybrid mode are fusion scores (about 0.03), not cosine similarities.
## What I learned
- Arabic PDF extraction is messy: some words come out with reversed "لا" ligatures (e.g. "دوالرات" instead of "دولارات"). NFKC normalization plus a few safe rule-based fixes helped; the rest is a known limitation.
- E5 models need `query:` / `passage:` prefixes, and the default multilingual MiniLM truncates at 128 tokens, which is why I used multilingual-e5-small (512).
- Smaller chunks were not better in my evaluation; I measured it instead of assuming.
- The two failures in the final run were retrieval misses (a chunk diluted by references, and an exact-code lookup); in both the model refused rather than invented an answer.

## Limitations
- No conversation memory: each question is answered independently.
- No OCR: scanned PDFs are rejected.
- Pure semantic search is weak on exact codes and numbers (hybrid BM25 + dense search would help).
- Small evaluation set from a single document.
- PDFs whose fonts lack a proper Unicode mapping extract as garbage; the pipeline detects this (share of unexpected characters) and rejects the file instead of indexing noise. OCR would be the next step.

## Future work
Hybrid search, conversation-aware question rewriting, OCR for scanned PDFs, a reranker, a local LLM option.

## Project structure
```
app/   ingest.py · chunking.py · embeddings.py · store.py · llm.py · rag.py · api.py
ui/    streamlit_app.py
eval/  questions.json · run_eval.py · results_log.csv
```