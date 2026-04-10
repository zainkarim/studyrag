# StudyRAG

A local RAG-powered study assistant. Upload course notes and PDFs, ask questions in plain English, and get answers grounded in your own material — with source citations down to the page number.

![StudyRAG UI](docs/screenshot.png)

---

## Stack

| Layer | Technology |
|---|---|
| Orchestration | LangChain |
| Vector store | ChromaDB (local) |
| Embeddings | `all-MiniLM-L6-v2` via HuggingFace sentence-transformers |
| LLM | OpenAI `gpt-3.5-turbo` |
| UI | Streamlit |
| Notebook | Jupyter |

---

## Setup

**1. Clone and create a virtual environment**
```bash
git clone <repo-url>
cd studyrag
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add your OpenAI API key**

Create a `.env` file in the project root:
```
OPENAI_API_KEY=sk-proj-...
```

Get a key at [platform.openai.com](https://platform.openai.com) → API keys. A $5 credit covers thousands of queries at ~$0.001 each.

---

## Usage

### Web UI (recommended)

```bash
streamlit run app.py
```

- Drag PDFs or `.txt` files into the sidebar to ingest them
- Type questions in the chat input
- Each answer shows an expandable **Sources** section with document name and page number
- Follow-up questions resolve correctly — conversation history is maintained across turns

### CLI — Ingest

```bash
python ingest.py --docs_dir ./docs
```

Loads all PDFs and `.txt` files in the directory, chunks them, embeds them, and persists to `./chroma_db`.

### CLI — Query

```bash
python query.py "What is ray tracing?"
```

Retrieves the top-4 relevant chunks and returns an answer with sources. Accepts `--k` to change the number of retrieved chunks.

### Jupyter Notebook

```bash
jupyter notebook exploration.ipynb
```

Walks through the full pipeline with visible intermediate state: raw chunks, embedding vectors, pairwise cosine similarity, per-chunk retrieval scores, and a final answered query. Includes an explanation of RAG architecture and chunking tradeoffs.

---

## Project Structure

```
studyrag/
├── app.py              # Streamlit chat UI
├── ingest.py           # Document ingestion pipeline
├── query.py            # RAG query functions (single-turn and conversational)
├── exploration.ipynb   # Pipeline walkthrough with intermediate inspection
├── requirements.txt
├── .env                # API key (not committed)
├── docs/               # Drop your PDFs and .txt files here
└── chroma_db/          # Persisted vector store (auto-created)
```

---

## How It Works

1. **Ingest** — documents are loaded, split into 500-token chunks (50-token overlap), and embedded into 384-dimensional vectors using a local sentence-transformer model
2. **Retrieve** — at query time, the question is embedded and the top-*k* most similar chunks are fetched from ChromaDB by L2 distance
3. **Condense** (conversational mode) — follow-up questions are first rewritten into standalone questions using the conversation history, so "who developed it?" resolves correctly without restating context
4. **Generate** — retrieved chunks are passed as context to GPT-3.5-turbo, which answers strictly from that material
