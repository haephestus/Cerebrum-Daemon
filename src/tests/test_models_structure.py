"""Canonical model ownership checks after model_inator was split by responsibility."""

from features.analysis.models.archive import (
    ArchivedNote,
    ArchivedNoteContent,
    CachedChunkAnalysis,
    _AnalysedChunks,
)
from features.bubbles.models.bubble import (
    CreateStudyBubble,
    StudyBubble,
    StudyBubbleWithCount,
    UpdateStudyBubble,
)
from features.cache.models.cache import (
    AnalysisToCache,
    NoteQueryToCache,
    RetrievedDocsCache,
    SemanticFingerprint,
)
from features.engrams.models.review import Review
from features.knowledgebase.models.taxonomy import (
    Domain,
    KnowledgeBase,
    Subject,
    Subtopic,
    Topic,
)
from features.notes.models.storage import (
    ContentDiff,
    InkDiff,
    InkDiffOp,
    Note,
    NoteInput,
    NoteManifest,
    NoteOut,
    Page,
    PageHistory,
    PageManifest,
)
from features.user.models.config import ModelConfig, OllamaConfig, User, UserConfig
from features.vectorstore.models.documents import DOC_TYPES, Chunk, FileMetadata
from features.vectorstore.models.query import Subquery, TranslatedQuery

OWNERS = {
    "Subtopic": "features.knowledgebase.models.taxonomy",
    "Topic": "features.knowledgebase.models.taxonomy",
    "Subject": "features.knowledgebase.models.taxonomy",
    "Domain": "features.knowledgebase.models.taxonomy",
    "KnowledgeBase": "features.knowledgebase.models.taxonomy",
    "User": "features.user.models.config",
    "ModelConfig": "features.user.models.config",
    "OllamaConfig": "features.user.models.config",
    "UserConfig": "features.user.models.config",
    "Subquery": "features.vectorstore.models.query",
    "TranslatedQuery": "features.vectorstore.models.query",
    "FileMetadata": "features.vectorstore.models.documents",
    "Chunk": "features.vectorstore.models.documents",
    "ContentDiff": "features.notes.models.storage",
    "InkDiffOp": "features.notes.models.storage",
    "InkDiff": "features.notes.models.storage",
    "PageHistory": "features.notes.models.storage",
    "PageManifest": "features.notes.models.storage",
    "Page": "features.notes.models.storage",
    "NoteManifest": "features.notes.models.storage",
    "Note": "features.notes.models.storage",
    "NoteInput": "features.notes.models.storage",
    "NoteOut": "features.notes.models.storage",
    "Review": "features.engrams.models.review",
    "CreateStudyBubble": "features.bubbles.models.bubble",
    "StudyBubble": "features.bubbles.models.bubble",
    "StudyBubbleWithCount": "features.bubbles.models.bubble",
    "UpdateStudyBubble": "features.bubbles.models.bubble",
    "_AnalysedChunks": "features.analysis.models.archive",
    "CachedChunkAnalysis": "features.analysis.models.archive",
    "ArchivedNoteContent": "features.analysis.models.archive",
    "ArchivedNote": "features.analysis.models.archive",
    "NoteQueryToCache": "features.cache.models.cache",
    "RetrievedDocsCache": "features.cache.models.cache",
    "AnalysisToCache": "features.cache.models.cache",
    "SemanticFingerprint": "features.cache.models.cache",
}


def test_all_36_classes_have_the_expected_owner():
    assert len(OWNERS) == 36
    for name, owner in OWNERS.items():
        assert globals()[name].__module__ == owner, name


def test_file_metadata_normalises_doc_type():
    meta = FileMetadata(
        title="t",
        domain="d",
        subject="s",
        authors=[],
        keywords=[],
        doc_type="EXAM-PAPER",
    )
    assert meta.doc_type == "exam_paper"
    assert "unknown" in DOC_TYPES
