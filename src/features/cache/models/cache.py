"""Cache wire DTOs."""

import hashlib
import json

from langchain_core.documents import Document
from pydantic import BaseModel

from features.vectorstore.models.query import TranslatedQuery


# ---------------------------CACHE MODELS---------------------------
class NoteQueryToCache(BaseModel):
    note_id: str
    bubble_id: str
    semantic_version: float
    content: TranslatedQuery


class RetrievedDocsCache(BaseModel):
    domain: str
    content: list[Document]
    semantic_fingerprint: str

    # metadata
    note_id: str
    bubble_id: str


class AnalysisToCache(BaseModel):
    analysis: str

    # metadata
    note_id: str
    bubble_id: str


# not in use
class SemanticFingerprint(BaseModel):
    note_id: str
    bubble_id: str
    semantic_version: float

    def canonical(self) -> str:
        payload = {
            "note_id": self.note_id,
            "bubble_id": self.bubble_id,
            "semantic_version": self.semantic_version,
        }
        return json.dumps(payload, separators=(",", ":"), sort_keys=True)

    def hash(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()
