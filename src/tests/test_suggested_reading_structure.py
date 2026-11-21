"""Canonical suggested-reading feature checks."""

from features.suggested_reading.api.routes import router_suggested_reading
from features.suggested_reading.models.seed import Seed
from features.suggested_reading.repository.suggested_reading import SuggestedReadingMixin
from features.suggested_reading.service.content_fetch import fetch_as_markdown
from features.suggested_reading.service.license_policy import decide
from features.suggested_reading.service.orchestrator import suggest
from features.suggested_reading.sources.registry import external_providers


def test_suggested_reading_canonical_owners():
    assert Seed.__module__ == "features.suggested_reading.models.seed"
    assert SuggestedReadingMixin.__module__ == "features.suggested_reading.repository.suggested_reading"
    assert fetch_as_markdown.__module__ == "features.suggested_reading.service.content_fetch"
    assert decide.__module__ == "features.suggested_reading.service.license_policy"
    assert suggest.__module__ == "features.suggested_reading.service.orchestrator"
    assert external_providers.__module__ == "features.suggested_reading.sources.registry"
    assert len(router_suggested_reading.routes) == 5
