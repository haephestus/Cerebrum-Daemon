"""Canonical vectorstore feature checks."""

from langchain_core.documents import Document

from features.vectorstore.models.documents import FileMetadata
from features.vectorstore.models.query import TranslatedQuery
from features.vectorstore.repository.faiss_store import get_or_create_store
from features.vectorstore.repository.vector_store import FaissVectorStore
from features.vectorstore.service.context_selector import (
    CHAIN_POLICY,
    ContextSelectorInator,
)
from features.vectorstore.service.embed import EmbeddInator
from features.vectorstore.service.embeddings import get_embeddings
from features.vectorstore.service.retriever import RetrieverInator


def test_vectorstore_canonical_owners():
    for obj, owner in (
        (get_or_create_store, "features.vectorstore.repository.faiss_store"),
        (FaissVectorStore, "features.vectorstore.repository.vector_store"),
        (get_embeddings, "features.vectorstore.service.embeddings"),
        (EmbeddInator, "features.vectorstore.service.embed"),
        (RetrieverInator, "features.vectorstore.service.retriever"),
        (ContextSelectorInator, "features.vectorstore.service.context_selector"),
        (TranslatedQuery, "features.vectorstore.models.query"),
        (FileMetadata, "features.vectorstore.models.documents"),
    ):
        assert obj.__module__ == owner


def test_embeddings_use_bounded_context(monkeypatch):
    import features.vectorstore.service.embeddings as embeddings

    captured = {}

    class FakeEmbeddings:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(embeddings, "OllamaEmbeddings", FakeEmbeddings)
    monkeypatch.setattr(embeddings, "_CLIENTS", {})

    client = embeddings.get_embeddings("probe")

    assert isinstance(client, FakeEmbeddings)
    assert captured["model"] == "probe"
    assert captured["num_ctx"] == embeddings.EMBED_NUM_CTX


def test_select_chain_orders_chunks_within_each_file():
    rows = {
        ("a", 5): {"zone": "body", "pdf_page_start": 5, "byte_start": 500},
        ("a", 2): {"zone": "body", "pdf_page_start": 2, "byte_start": 200},
        ("b", 1): {"zone": "body", "pdf_page_start": 1, "byte_start": 100},
    }
    docs = [
        Document(
            page_content=f"chunk {index}",
            metadata={"file_fingerprint": fingerprint, "chunk_index": index},
        )
        for fingerprint, index in (("a", 5), ("b", 1), ("a", 2))
    ]

    class FakeChunkRegistry:
        @staticmethod
        def get_chunks(refs):
            return {ref: rows[ref] for ref in refs if ref in rows}

    class FakeFileRegistry:
        @staticmethod
        def get_by_fingerprint(_fingerprint):
            return {"doc_type": "textbook"}

    selector = ContextSelectorInator(
        chunk_registry=FakeChunkRegistry(),
        file_registry=FakeFileRegistry(),
    )

    ordered = selector.select_chain(
        [docs],
        query_text="chunk",
        top_k=3,
        policy=CHAIN_POLICY,
    )

    assert [
        (doc.metadata["file_fingerprint"], doc.metadata["chunk_index"])
        for doc in ordered
    ] == [("a", 2), ("a", 5), ("b", 1)]
