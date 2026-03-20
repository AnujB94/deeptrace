# 🧠 Semantic Research Engine

Find real experiences about any topic from Reddit, Quora, Medium, and X — semantically filtered and structured by GPT-4.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your OpenAI key

```bash
export OPENAI_API_KEY=sk-...
# or create a .env file:
echo "OPENAI_API_KEY=sk-..." > .env
```

### 3. Run via CLI

```bash
python cli.py "how to get into quant finance in Mumbai"
python cli.py "best way to switch from SWE to product management"
python cli.py --json "what it's like to work at a startup in India" > results.json
```

### 4. Run as API server

```bash
uvicorn api.server:app --reload --port 8000
```

Then POST to `http://localhost:8000/research`:
```json
{ "query": "how to break into VC in India" }
```

---

## Pipeline Overview

```
User Query
  ↓
Query Decomposer       — GPT-4 extracts: topic, location, intent, keywords
  ↓
Multi-Source Retriever — DuckDuckGo scrape across Reddit, Quora, Medium, X
  ↓
Semantic Filter        — GPT-4-mini keeps only relevant posts
  ↓
Information Extractor  — GPT-4-mini pulls structured JSON from each post
  ↓
Pattern Discoverer     — GPT-4 clusters posts into named patterns
  ↓
Summary Generator      — GPT-4 writes a final research brief
```

---

## Cost estimate

| Query complexity | API calls | Approx. cost |
|-----------------|-----------|--------------|
| Simple          | ~15       | $0.05–0.10   |
| Medium          | ~25       | $0.10–0.25   |
| Complex         | ~40       | $0.25–0.50   |

---

## Project Structure

```
semantic-research-engine/
├── pipeline/
│   └── engine.py        # Core pipeline (all 6 steps)
├── api/
│   └── server.py        # FastAPI REST server
├── cli.py               # Command-line interface
├── requirements.txt
└── README.md
```

---

## Extending it

### Add Reddit API (richer data)
Install `praw`, get credentials at reddit.com/prefs/apps, use `PRAW` client in `retrieve_all()`.

### Add vector search (FAISS)
```bash
pip install faiss-cpu sentence-transformers
```
Embed `post.text` → store in FAISS index → query by semantic similarity.

### Add caching
Wrap `run_pipeline()` with Redis cache keyed on query hash to avoid re-fetching.

### Turn into SaaS
- Add auth (Clerk / Supabase)
- Store results in Postgres
- Build UI with Next.js
- Add Stripe for usage-based billing
