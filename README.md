# RAG with LangChain

A hands-on **Retrieval-Augmented Generation (RAG)** learning project. Load documents from PDF, text, or the web, ask a question, and get an answer grounded in retrieved context — running locally with **Ollama** and **Hugging Face** embeddings.

Built step-by-step to understand each stage: **load → chunk → embed → retrieve → generate**.

## Features

- **Multiple document sources** — PDF, plain text, and web pages
- **Local LLM** — [Ollama](https://ollama.com/) with `qwen3:4b`
- **Semantic search** — FAISS + `sentence-transformers/all-MiniLM-L6-v2`
- **Explicit pipeline** — debug print steps in `helper.py` so you can see each stage
- **CI/CD** — GitHub Actions for lint, tests, and packaging ([guide](docs/CICD.md))

## How it works

```
Documents → Split into chunks → Embed → FAISS index → Retrieve top-3 → Prompt LLM → Answer
```

| Stage | Technology |
|-------|------------|
| Load | LangChain `PyPDFLoader`, `TextLoader`, `WebBaseLoader` |
| Chunk | `RecursiveCharacterTextSplitter` (1000 chars, 200 overlap) |
| Embed | Hugging Face `all-MiniLM-L6-v2` |
| Store | FAISS (in-memory, rebuilt per query) |
| Generate | Ollama `qwen3:4b` |

For architecture details, see [DESIGN.md](DESIGN.md).

## Prerequisites

- **Python 3.11+**
- **[Ollama](https://ollama.com/)** installed and running
- Ollama model pulled:

```bash
ollama pull qwen3:4b
```

## Installation

```bash
git clone git@github.com:sirichandanavuppu-sudo/RAG-with-LangChain.git
cd RAG-with-LangChain
pip install -r loaders/requirements.txt
```

The first run downloads the embedding model (~90 MB). PyTorch is included for local embeddings.

Optional `.env` file in the project root (via `python-dotenv`):

```env
# Add any future env vars here; Ollama uses localhost by default
```

## Usage

Run scripts from the `loaders/` directory. **Ollama must be running.**

### Text file

```bash
cd loaders
python textLoader.py
```

Reads `today_news.txt` and answers: *"What is the news about?"*

### PDF

```bash
cd loaders
python pdfLoader.py
```

Update the PDF path in `pdfLoader.py` to point at your file, then asks about skills on the resume.

### Web page

```bash
cd loaders
python webLoader.py
```

Loads [LangChain docs](https://docs.langchain.com/) and answers: *"What is LangChain?"*

### Chunking experiment

```bash
python chunking/characterTextSplitter.py
```

Standalone script to explore `CharacterTextSplitter` behavior.

## Project structure

```
├── .github/workflows/   # CI (lint + test) and CD (package artifact)
├── chunking/            # Text splitter experiments
├── docs/
│   └── CICD.md          # CI/CD learning guide
├── loaders/
│   ├── helper.py        # Core RAG pipeline
│   ├── pdfLoader.py
│   ├── textLoader.py
│   ├── webLoader.py
│   └── requirements.txt
├── tests/               # Unit tests (fake LLM/embeddings for fast CI)
├── DESIGN.md            # Full design document
├── pyproject.toml       # pytest + ruff config
└── requirements-dev.txt # Lightweight deps for tests / CI
```

## Development

### Run tests locally

```bash
pip install -r requirements-dev.txt
pytest -v
```

### Lint (same checks as CI)

```bash
ruff check .
ruff format --check .
```

Auto-fix:

```bash
ruff check --fix .
ruff format .
```

### CI/CD

On every push or PR to `main`, GitHub Actions runs:

1. **Lint** — Ruff
2. **Test** — pytest on Python 3.11 and 3.12

After CI passes on `main`, the **CD** workflow packages a `.tar.gz` artifact. See [docs/CICD.md](docs/CICD.md) for the full walkthrough.

## Configuration

Defaults in `loaders/helper.py`:

| Setting | Value |
|---------|-------|
| Chunk size | 1000 |
| Chunk overlap | 200 |
| Retrieval k | 3 |
| LLM | `qwen3:4b` (temperature 0.3) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |

## Current limitations

- Vector index is **in-memory** — rebuilt on every question (no persistence yet)
- No web UI or API — command-line scripts only
- Answers are not strictly constrained to retrieved context (prompt can be improved)
- ChromaDB is listed in dependencies but not wired up yet (planned in [DESIGN.md](DESIGN.md))

## Roadmap

See [DESIGN.md § Proposed Evolution](DESIGN.md#10-proposed-evolution-roadmap) for planned phases: reusable module/CLI, persistent Chroma store, better prompts with citations, optional UI.

## License

No license specified yet.
