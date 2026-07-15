# RAG Chunking Lab

Compare **eight chunking strategies** for RAG on the same document, with the same TF-IDF retriever, and score which ones actually surface the gold answer span.

## Strategies

| Strategy | Idea |
|---|---|
| `fixed_size` | Character windows + overlap |
| `sliding_words` | Word window / stride (token proxy) |
| `sentence` | Group N sentences with overlap |
| `recursive` | LangChain-style separator hierarchy |
| `markdown_headers` | One chunk per `##` section |
| `paragraph` | Blank-line paragraphs, merged to a max size |
| `semantic` | Merge sentences while adjacent TF-IDF cosine stays above a threshold; break on topic shift or max size |
| `title_based` | Detect titles/headings (markdown, numbered, Title Case); chunk body under each title and prefix `Title: …` |

## Metrics

- Chunk count / avg / min / max size  
- Retrieval top-k (TF-IDF cosine)  
- **Gold coverage** — token overlap of gold span vs best hit  
- **Substring hit** — whether the gold sentence appears intact in a retrieved chunk  

## Quick start

```bash
cd rag-chunking-lab
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8041
```

Open http://localhost:8041

## API

- `GET /api/strategies`  
- `GET /api/document`  
- `POST /api/chunk` — `{ "strategy": "recursive" }`  
- `POST /api/compare` — `{ "question", "gold", "top_k" }`  

Swap the sample in `data/ops_guide.md` for your own corpus.

## Why this portfolio piece

Chunking is where many RAG systems silently fail. This lab makes the tradeoffs visible: structure-aware and **title-based** chunks keep policy facts together; **semantic** breaks follow topic shifts; windows help dense prose; recursive is a strong default — but you should **measure**, not guess.

Upgrade path: swap the TF-IDF proxy in `semantic_chunking` for `sentence-transformers` embeddings.

## Author

Shrinidhi Mahishi — Principal Data Scientist · RAG / GenAI
