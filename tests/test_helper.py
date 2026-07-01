from pathlib import Path

import pytest
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from helper import ask_from_docs, build_context, split_documents

SAMPLE_NEWS = Path(__file__).parent.parent / "loaders" / "today_news.txt"


@pytest.fixture
def sample_docs():
    return [
        Document(page_content="Generative AI is changing the world."),
        Document(page_content="RAG helps LLMs access private data."),
    ]


@pytest.fixture
def fake_embeddings():
    return FakeEmbeddings(size=384)


@pytest.fixture
def fake_llm():
    return FakeListChatModel(responses=["RAG retrieves relevant context for the LLM."])


def test_split_documents_creates_chunks(sample_docs):
    chunks = split_documents(sample_docs, chunk_size=40, chunk_overlap=5)
    assert len(chunks) >= 2
    assert all(chunk.page_content for chunk in chunks)


def test_build_context_joins_documents(sample_docs):
    context = build_context(sample_docs)
    assert "Generative AI" in context
    assert "RAG helps" in context


def test_ask_from_docs_with_fakes(sample_docs, fake_llm, fake_embeddings):
    answer = ask_from_docs(
        sample_docs,
        "What is RAG?",
        llm=fake_llm,
        embeddings=fake_embeddings,
    )
    assert "RAG" in answer


def test_text_loader_reads_sample_news_file():
    loader = TextLoader(str(SAMPLE_NEWS), encoding="utf-8")
    docs = loader.load()
    assert len(docs) == 1
    assert docs[0].page_content.strip()
    assert docs[0].metadata["source"].endswith("today_news.txt")
