from pydantic import BaseModel

# ============================================================================
# RESPONSE MODELS
# ============================================================================


class AnalysisResponse(BaseModel):
    status: str
    cached: bool
    version: float
    analysis: list[dict] | None = None
    message: str | None = None


class CacheStatusResponse(BaseModel):
    exists: bool
    is_current: bool
    cached_version: float | None = None
    current_version: float
    needs_update: bool
    cached_at: str | None = None
