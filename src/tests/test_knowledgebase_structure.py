"""Canonical knowledgebase feature checks."""

from features.filesystem.paths import CerebrumPaths, file_walker_inator
from features.knowledgebase.api.routes import router
from features.knowledgebase.models.requests import BatchProcessRequest, SearchRequest
from features.knowledgebase.repository.file_registry import FileRegisterInator
from features.knowledgebase.service.file_index import knowledgebase_index_inator
from features.knowledgebase.service.manager import KnowledgebaseManager


def test_knowledgebase_canonical_owners():
    assert CerebrumPaths.__module__ == "features.filesystem.paths"
    assert file_walker_inator.__module__ == "features.filesystem.paths"
    assert knowledgebase_index_inator.__module__ == "features.knowledgebase.service.file_index"
    assert BatchProcessRequest.__module__ == "features.knowledgebase.models.requests"
    assert SearchRequest.__module__ == "features.knowledgebase.models.requests"
    assert FileRegisterInator.__module__ == "features.knowledgebase.repository.file_registry"
    assert KnowledgebaseManager.__module__ == "features.knowledgebase.service.manager"
    assert len(router.routes) == 28
