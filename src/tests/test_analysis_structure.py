"""Canonical analysis/cache feature checks."""

from features.analysis.api.routes import router_analysis
from features.analysis.repository.archive import AnalysisArchiveInator
from features.analysis.service.pipeline import active_analysis
from features.cache.cache_inator import make_cache


def test_analysis_canonical_owners():
    assert router_analysis.prefix == "/learn"
    assert len(router_analysis.routes) == 10
    assert AnalysisArchiveInator.__module__ == "features.analysis.repository.archive"
    assert active_analysis.__module__ == "features.analysis.service.pipeline"
    assert make_cache.__module__ == "features.cache.cache_inator"
