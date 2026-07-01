# CI/CD Guide — RAG with LangChain

This guide explains the pipelines added to this project and how to learn from them hands-on.

## What is CI vs CD?

| Term | Meaning | In this project |
|------|---------|-----------------|
| **CI** (Continuous Integration) | Automatically **verify** every code change | Lint + tests on every push/PR |
| **CD** (Continuous Delivery/Deployment) | Automatically **package or ship** verified code | Build `.tar.gz` artifact after CI passes on `main` |

```mermaid
flowchart LR
    A[Push code / Open PR] --> B[CI: Lint]
    B --> C[CI: Tests]
    C --> D{Branch main?}
    D -->|Yes| E[CD: Package artifact]
    D -->|No| F[Stop — PR feedback only]
    E --> G[Download from Actions tab]
    H[Push tag v1.0.0] --> I[CD: GitHub Release]
```

---

## Files added

```
.github/workflows/
├── ci.yml          # Runs on push + pull_request
└── cd.yml          # Runs after CI succeeds on main; releases on tags

tests/
├── test_helper.py  # RAG pipeline unit tests (fake LLM/embeddings)
└── test_chunking.py

requirements-dev.txt   # Lightweight deps for CI (no torch)
pyproject.toml         # pytest + ruff config
```

---

## CI pipeline (`ci.yml`)

**Triggers:** push or pull request to `main`

**Jobs:**

1. **Lint** — `ruff check` and `ruff format --check`
2. **Test** — `pytest` on Python 3.11 and 3.12

**Why no Ollama in CI?**  
GitHub Actions runners do not have your local Ollama model. Tests use LangChain fakes:

- `FakeEmbeddings` — instant vectors, no `sentence-transformers` / torch
- `FakeListChatModel` — canned LLM responses

This keeps CI fast (~1–2 minutes) while still testing your RAG wiring.

### Run CI locally (before you push)

```bash
pip install -r requirements-dev.txt
ruff check .
ruff format --check .
pytest -v
```

Auto-fix formatting:

```bash
ruff format .
```

---

## CD pipeline (`cd.yml`)

**Triggers:**

| Event | What happens |
|-------|----------------|
| CI completes successfully on `main` | Builds `rag-app.tar.gz` and uploads as a workflow artifact |
| Manual **Run workflow** in GitHub | Same packaging (good for practice) |
| Push a tag like `v0.1.0` | Creates a GitHub Release with the archive attached |

**Artifact retention:** 14 days (configurable in `cd.yml`).

### Try CD yourself

1. Push the CI/CD files to GitHub.
2. Open **Actions** → **CI** → confirm green checks.
3. Open **Actions** → **CD** → find the artifact `rag-app-<commit-sha>`.
4. Optional release:

```bash
git tag v0.1.0
git push origin v0.1.0
```

Then check **Releases** on GitHub.

---

## How tests map to your RAG code

| Test | What it proves |
|------|----------------|
| `test_split_documents_creates_chunks` | Chunking stage works |
| `test_build_context_joins_documents` | Context string is built correctly |
| `test_ask_from_docs_with_fakes` | Full pipeline: split → FAISS → retrieve → LLM |
| `test_text_loader_reads_sample_news_file` | Text loader + sample file |
| `test_character_splitter_respects_newlines` | Chunking experiment logic |

`helper.py` was refactored slightly:

- `split_documents()` and `build_context()` are pure, testable functions
- `ask_from_docs(..., llm=..., embeddings=...)` accepts fakes in tests
- Heavy models load **lazily** only when you omit those arguments (local runs)

---

## Learning exercises (try these next)

### 1. Break the build on purpose
Change a test assertion, push a branch, open a PR — watch CI fail. Fix it and see checks turn green.

### 2. Add a failing lint rule
Add an unused import in a file; `ruff check` should fail.

### 3. Add test coverage
- Test that `DEFAULT_RETRIEVAL_K` chunks are returned (with controlled doc sizes)
- Add a PDF loader test with a tiny fixture PDF

### 4. Add a coverage report
In `ci.yml`, change the test step to:

```yaml
run: pip install pytest-cov && pytest -v --cov=loaders --cov-report=term-missing
```

### 5. Cache embedding models (integration job)
Add a separate **integration** job that runs only on `main`, installs full `loaders/requirements.txt`, and runs tests marked `@pytest.mark.integration`. Use `actions/cache` for Hugging Face hub files.

### 6. Deploy somewhere (advanced CD)
Replace the tar artifact step with:

- **Docker** — build image, push to GitHub Container Registry (`ghcr.io`)
- **Streamlit Cloud / Render** — deploy a future web UI when you add one

### 7. Branch protection
On GitHub: **Settings → Branches → Add rule** for `main`:

- Require status checks: `Lint`, `Test (Python 3.11)`, `Test (Python 3.12)`
- Require PR before merging

This enforces CI before any merge — standard team practice.

---

## Dependency layout

| File | Used for |
|------|----------|
| `requirements-dev.txt` | CI + local fast tests |
| `loaders/requirements-ci.txt` | Core runtime without torch |
| `loaders/requirements.txt` | Full local dev (embeddings + torch) |

Install for full local RAG (with real models):

```bash
pip install -r loaders/requirements.txt
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| CI fails on import | Ensure package is in `requirements-dev.txt` |
| Tests pass locally, fail in CI | Match Python version; run `ruff format --check` |
| CD does not run | CD waits for **CI success on main**; merge PR first |
| `release-on-tag` permission error | Repo **Settings → Actions → General** → Workflow permissions → Read and write |

---

## Glossary

| Term | Definition |
|------|------------|
| **Workflow** | YAML file defining automation (`.github/workflows/*.yml`) |
| **Job** | Group of steps that run on one runner (e.g. `lint`, `test`) |
| **Step** | Single action (checkout, pip install, pytest) |
| **Artifact** | File saved by a workflow (our `.tar.gz` bundle) |
| **Matrix** | Run the same job with multiple variants (Python 3.11 / 3.12) |
| **workflow_run** | Trigger a workflow when another workflow finishes |
