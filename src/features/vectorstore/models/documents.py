"""Ingestion document metadata DTOs."""

from pydantic import BaseModel, field_validator


# Document types the ingestion router dispatches on. `unknown` is the safe
# fallback when the classifier is unsure or emits something off-vocabulary —
# downstream type-specific parsers treat it as "use the generic path".
DOC_TYPES = {
    "textbook",
    "exam_paper",
    "scientific_article",
    "notes",
    "reference",
    "unknown",
}

# Synonyms an LLM tends to emit, mapped onto the controlled vocabulary.
_DOC_TYPE_ALIASES = {
    "exam": "exam_paper",
    "past_paper": "exam_paper",
    "test": "exam_paper",
    "paper": "scientific_article",
    "article": "scientific_article",
    "journal": "scientific_article",
    "journal_article": "scientific_article",
    "research_paper": "scientific_article",
    "book": "textbook",
    "note": "notes",
    "manual": "reference",
    "handbook": "reference",
    "dictionary": "reference",
}


class FileMetadata(BaseModel):
    title: str
    domain: str
    subject: str
    authors: str | list[str]
    keywords: str | list[str]
    doc_type: str = "unknown"

    @field_validator("doc_type", mode="before")
    @classmethod
    def _normalise_doc_type(cls, v):
        if not v:
            return "unknown"
        normalised = str(v).strip().lower().replace("-", "_").replace(" ", "_")
        normalised = _DOC_TYPE_ALIASES.get(normalised, normalised)
        return normalised if normalised in DOC_TYPES else "unknown"


class Chunk(BaseModel):
    pass
