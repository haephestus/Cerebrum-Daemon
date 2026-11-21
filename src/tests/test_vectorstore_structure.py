"""Canonical vectorstore feature checks."""

from features.vectorstore.models.documents import FileMetadata
from features.vectorstore.models.query import TranslatedQuery
from features.vectorstore.repository.faiss_store import get_or_create_store
from features.vectorstore.repository.vector_store import FaissVectorStore
from features.vectorstore.service.context_selector import ContextSelectorInator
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
