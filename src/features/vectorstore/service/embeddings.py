"""
vectorstore.embeddings_inator
======================================
The single place OllamaEmbeddings is constructed.

Before this, `OllamaEmbeddings(model=...)` was instantiated ad hoc in ~6
modules (knowledgebase, cache, archive, retrieve, chunk_analyser), each
re-reading the embedding model from config in its own way. That made the
embedding backend impossible to swap or mock in one place and meant every
call site paid a fresh client construction.

get_embeddings() resolves the configured embedding model once, caches one
client per model name (the clients are stateless HTTP wrappers, so sharing
is safe), and is the only embedding entrypoint the rest of the codebase
should use.
"""

from __future__ import annotations

from typing import Optional

from langchain_ollama import OllamaEmbeddings

from features.user.service.config import ConfigManager

# model name -> shared client. OllamaEmbeddings holds no per-call state, so
# one instance per model is reusable across threads/requests.
_CLIENTS: dict[str, OllamaEmbeddings] = {}

# Qwen3-embedding defaults to an 8K context in Ollama, which tries to reserve
# >1GB on the GPU here and makes every embed() fail with cudaMalloc OOM. KB
# chunks are a few thousand characters at most, so 2K is enough and keeps
# retrieval usable on this machine.
EMBED_NUM_CTX = 2048


def resolve_embedding_model(model: str | None = None) -> str:
    """Return the embedding model to use: the explicit argument if given,
    else the configured one. Raises if neither is available so callers fail
    loudly at construction rather than at first embed()."""
    if model:
        return model
    configured = ConfigManager().load_config().models.embedding_model
    if not configured:
        raise ValueError("Embedding model not configured")
    return configured


def get_embeddings(model: str | None = None) -> OllamaEmbeddings:
    """Shared OllamaEmbeddings for `model` (or the configured default)."""
    resolved = resolve_embedding_model(model)
    client = _CLIENTS.get(resolved)
    if client is None:
        client = OllamaEmbeddings(model=resolved, num_ctx=EMBED_NUM_CTX)
        _CLIENTS[resolved] = client
    return client
