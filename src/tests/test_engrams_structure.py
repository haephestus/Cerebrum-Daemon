"""Canonical engrams HTTP/service/model checks."""

from features.analysis.api.routes import router_analysis
from features.engrams.api.routes import router_engrams
from features.engrams.models.engram import EngramGenerationRequest
from features.engrams.service.attempts import fetch_flashcards
from features.engrams.service.generation import generate_engram_for_level


def test_engrams_canonical_owners():
    assert EngramGenerationRequest.__module__ == "features.engrams.models.engram"
    assert fetch_flashcards.__module__ == "features.engrams.service.attempts"
    assert generate_engram_for_level.__module__ == "features.engrams.service.generation"


def test_engram_router_order_is_load_bearing():
    assert router_analysis.prefix == router_engrams.prefix == "/learn"
    assert len(router_engrams.routes) == 11
    paths = [r.path for r in router_engrams.routes]
    void_path = "/learn/engrams/mcq/{engram_id}/void-and-regenerate"
    assert void_path in paths
    assert paths.index(void_path) < paths.index(
        "/learn/engrams/{engram_type}/{bubble_id}/{note_id}"
    )
    assert [r.path for r in router_analysis.routes] == [
        "/learn/analysis_status/{note_id}",
        "/learn/active_analysis/{bubble_id}/{filename}",
        "/learn/passive_analysis/{bubble_id}/{filename}",
        "/learn/analysis_status/{bubble_id}/{filename}",
        "/learn/invalidate_analysis_cache/{bubble_id}/{filename}",
        "/learn/fetch/analysis",
        "/learn/fetch/analysis/full",
        "/learn/archive/{bubble_id}/{note_id}",
        "/learn/archive/{bubble_id}",
        "/learn/archive/clear/{bubble_id}",
    ]
