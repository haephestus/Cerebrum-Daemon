"""Request-body models for the knowledgebase HTTP surface."""

from typing import Optional

from pydantic import BaseModel


class BatchProcessRequest(BaseModel):
    file_fingerprints: list[str] | None = None
    limit: int | None = None


class FileAccessGrant(BaseModel):
    principal_type: str  # 'user' or 'org'
    principal_id: str


class SearchRequest(BaseModel):
    query: str
    domains: Optional[list[str]] = None
    subjects: Optional[list[str]] = None
    k: int = 5


class DeleteByMetadataRequest(BaseModel):
    collection_name: str
    domain: str = "default"
    subject: str = "default"
    metadata_filter: dict
