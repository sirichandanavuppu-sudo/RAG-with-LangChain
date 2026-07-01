# RAG System — Design Document

## 1. Overview

This project is a **local, document-grounded question-answering system** built with Retrieval-Augmented Generation (RAG). A user loads documents from one or more sources, asks a natural-language question, and the system retrieves the most relevant text chunks and uses a local LLM to produce an answer grounded in that context.

### Goals

- Learn and implement each RAG stage explicitly (load → chunk → embed → retrieve → generate).
- Run entirely on the local machine using Ollama for inference and Hugging Face for embeddings.
- Support multiple document source types: PDF, plain text, and web pages.
- Keep the pipeline simple and readable before adding persistence, APIs, or UI.

### Non-goals (current version)

- Multi-user or production deployment.
- Persistent vector database across sessions.
- Authentication, rate limiting, or observability.
- Automated evaluation or benchmark suites.

---

## 2. High-Level Architecture

```mermaid
flowchart TB
    subgraph Sources
        PDF[PDF files]
        TXT[Text files]
        WEB[Web URLs]
    end

    subgraph Load
        PL[PyPDFLoader]
        TL[TextLoader]
        WL[WebBaseLoader]
    end

    subgraph Core["RAG Core (helper.py)"]
        SPLIT[RecursiveCharacterTextSplitter]
        EMB[HuggingFaceEmbeddings]
        VS[FAISS Vector Store]
        RET[Retriever k=3]
        CTX[Context Builder]
        PROMPT[ChatPromptTemplate]
        LLM[ChatOllama qwen3:4b]
    end

    PDF --> PL
    TXT --> TL
    WEB --> WL

    PL --> DOCS[LangChain Documents]
    TL --> DOCS
    WL --> DOCS

    DOCS --> SPLIT --> EMB --> VS --> RET
    Q[User Question] --> RET
    RET --> CTX --> PROMPT --> LLM --> A[Answer]
```

Each loader script is a thin entry point: load documents, call `ask_from_docs(docs, question)`, print the answer.

---

## 3. Data Flow

| Step | Input | Output | Module |
|------|--------|--------|--------|
| 1. Load | File path or URL | `list[Document]` with `page_content` and `metadata` | `pdfLoader.py`, `textLoader.py`, `webLoader.py` |
| 2. Split | Documents | Smaller `Document` chunks | `helper.py` — `RecursiveCharacterTextSplitter` |
| 3. Embed | Chunks | Vector representations (384-dim) | `helper.py` — `all-MiniLM-L6-v2` |
| 4. Index | Embeddings + chunks | In-memory FAISS index | `helper.py` — `FAISS.from_documents` |
| 5. Retrieve | Question + index | Top **k=3** similar chunks | `helper.py` — `as_retriever` |
| 6. Generate | Context + question | Natural-language answer | `helper.py` — Ollama + prompt chain |

### Document model

LangChain `Document` objects carry:

- **`page_content`**: Raw text used for embedding and context.
- **`metadata`**: Source info (e.g. page number for PDFs, file path for text, URL for web).

Retrieval currently uses **content only**; metadata is not used for filtering.

---

## 4. Components

### 4.1 Document loaders (`loaders/`)

| Script | Loader | Source | Example question |
|--------|--------|--------|------------------|
| `pdfLoader.py` | `PyPDFLoader` | Local PDF | Skills on a resume |
| `textLoader.py` | `TextLoader` | Local `.txt` (UTF-8) | Summary of news article |
| `webLoader.py` | `WebBaseLoader` | HTTP URL | What is LangChain? |

Loaders are independent runnable scripts. They do not share a CLI or configuration file.

### 4.2 RAG orchestration (`loaders/helper.py`)

Central function: **`ask_from_docs(docs, question) -> str`**

Responsibilities:

1. Split documents into chunks (`chunk_size=1000`, `chunk_overlap=200`).
2. Build a **new** FAISS index on every call (no reuse).
3. Retrieve top 3 chunks by semantic similarity to the question.
4. Concatenate chunk text into a single context string.
5. Invoke the LLM with a fixed system/human prompt template.
6. Return the parsed string answer.

Shared singletons (module level):

- **LLM**: `ChatOllama(model="qwen3:4b", temperature=0.3)`
- **Embeddings**: `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")`

### 4.3 Chunking experiment (`chunking/characterTextSplitter.py`)

Standalone script exploring **`CharacterTextSplitter`** with newline separators, small `chunk_size=50` and `chunk_overlap=10`. Not wired into the main RAG pipeline; used to understand splitter behavior in isolation.

---

## 5. Technology Stack

| Layer | Choice | Rationale |
|-------|--------|-----------|
| Orchestration | LangChain (`langchain_core`, `langchain_community`, `langchain_text_splitters`) | Standard abstractions for loaders, splitters, vector stores, prompts |
| LLM | Ollama — `qwen3:4b` | Local, no API keys, low latency for learning |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Small, fast, 384-dimensional vectors |
| Vector store | **FAISS** (in-memory) | Simple setup; no server process |
| PDF | `pypdf` via `PyPDFLoader` | Common PDF text extraction |
| Web | `beautifulsoup4` via `WebBaseLoader` | HTML → text |
| Config | `python-dotenv` | Optional env vars via `.env` |

### Dependencies note

`requirements.txt` lists **ChromaDB** and `langchain-chroma`, but the implemented pipeline uses **FAISS**. Chroma is reserved for a future persistent-store design.

Additional runtime packages used in code but not pinned in `requirements.txt` (should be added for reproducibility):

- `langchain-ollama`
- `langchain-community`
- `faiss-cpu` (or `faiss-gpu`)

---

## 6. Directory Structure

```
RAG without AI help/
├── DESIGN.md                 # This document
├── chunking/
│   └── characterTextSplitter.py   # Splitter learning script
└── loaders/
    ├── helper.py             # RAG pipeline (split, embed, retrieve, generate)
    ├── pdfLoader.py          # PDF entry point
    ├── textLoader.py         # Text file entry point
    ├── webLoader.py          # Web URL entry point
    ├── requirements.txt      # Python dependencies
    └── today_news.txt        # Sample text for textLoader
```

---

## 7. Configuration

| Parameter | Value | Location |
|-----------|-------|----------|
| Chunk size | 1000 characters | `helper.py` |
| Chunk overlap | 200 characters | `helper.py` |
| Retrieval **k** | 3 | `helper.py` |
| LLM model | `qwen3:4b` | `helper.py` |
| LLM temperature | 0.3 | `helper.py` |
| Embedding model | `all-MiniLM-L6-v2` | `helper.py` |

Environment variables (via `.env`, optional):

- No required secrets today; Ollama is assumed to run locally on default host/port.

**Prerequisites:**

1. Python 3.10+ recommended.
2. Ollama installed with `qwen3:4b` pulled.
3. First Hugging Face embedding run downloads model weights (~90MB).

---

## 8. Prompt Design

**System message:**

> You are a helpful assistant for question-answering tasks.

**Human message template:**

```
Context: {context}

Question: {question}

Answer:
```

The model is instructed only to be helpful; there is no explicit “answer only from context” or “say I don’t know” guardrail. That is a known gap for hallucination control.

---

## 9. Current Limitations

1. **No persistence** — FAISS index is rebuilt on every `ask_from_docs` call; large corpora will be slow.
2. **No incremental ingest** — Cannot add documents to an existing index without reprocessing all chunks.
3. **Ephemeral retrieval** — Same documents re-embedded on every question.
4. **Fixed hyperparameters** — Chunk size, k, and models are hardcoded.
5. **No citation / source attribution** — Answers do not reference chunk metadata (page, URL, file).
6. **Weak grounding prompt** — LLM may answer beyond retrieved context.
7. **Path portability** — `textLoader.py` uses an absolute Windows path; PDF loader uses a relative path.
8. **Dependency drift** — Chroma listed but unused; some LangChain packages not in `requirements.txt`.

---

## 10. Proposed Evolution (Roadmap)

Phases are ordered by typical learning and utility payoff.

### Phase 1 — Consolidate core

- Extract `ask_from_docs` into a reusable package (e.g. `rag/` module).
- Single CLI: `python -m rag ask --source pdf --path file.pdf --question "..."`.
- Pin all dependencies in `requirements.txt`.
- Relative paths and a `data/` folder for sample files.

### Phase 2 — Persistent vector store

- Replace per-query FAISS build with **Chroma** (already in dependencies).
- Commands: `ingest` (build/update index) and `query` (retrieve + generate only).
- Store collection name and embedding model in config.

### Phase 3 — Quality improvements

- Prompt: require answers from context only; return “not found” when unsupported.
- Return sources (metadata) with each answer.
- Tune chunk size / overlap per document type.
- Optional: MMR or re-ranking for retrieval diversity.

### Phase 4 — Interface (optional)

- Simple FastAPI or Streamlit UI for upload + chat.
- Session history (out of RAG scope unless needed).

---

## 11. Operational Notes

### Running a loader

From the project root (with venv activated and deps installed):

```bash
cd loaders
python pdfLoader.py
python textLoader.py
python webLoader.py
```

Ensure Ollama is running before invoking any script that calls `helper.py`.

### Expected behavior

Scripts print step labels (`A. Splitting`, `B. Creating FAISS`, etc.) for debugging the pipeline stages. This is intentional for learning visibility.

### Failure modes

| Failure | Likely cause |
|---------|----------------|
| Ollama connection error | Ollama not running or model not pulled |
| PDF not found | Wrong relative path from cwd |
| Empty / poor answers | Chunking too coarse, k too low, or off-topic retrieval |
| Slow first run | Embedding model download; large document embed |

---

## 12. CI/CD

Automated pipelines run on GitHub Actions. Full learning guide: [`docs/CICD.md`](docs/CICD.md).

| Workflow | Trigger | Purpose |
|----------|---------|---------|
| **CI** (`.github/workflows/ci.yml`) | Push / PR to `main` | Ruff lint + pytest (Python 3.11 & 3.12) |
| **CD** (`.github/workflows/cd.yml`) | CI success on `main`, manual dispatch, or `v*` tags | Package `.tar.gz` artifact; GitHub Release on tags |

Tests use `FakeEmbeddings` and `FakeListChatModel` so CI does not need Ollama or torch. Local full-stack runs still use Ollama and Hugging Face via lazy loading in `helper.py`.

---

## 13. Glossary

| Term | Meaning |
|------|---------|
| **RAG** | Retrieval-Augmented Generation — augment LLM prompts with retrieved documents |
| **Chunk** | A segment of source text after splitting |
| **Embedding** | Dense vector representing semantic meaning of text |
| **FAISS** | Facebook AI Similarity Search — library for fast vector similarity |
| **Retriever** | Component that finds top-k chunks for a query |
| **k** | Number of chunks returned per query |

---

## 14. Document History

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 0.1 | 2026-07-01 | — | Initial design doc from existing codebase |
| 0.2 | 2026-07-01 | — | Added CI/CD section and pipeline reference |
