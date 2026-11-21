"""Study bubble DTOs."""

from datetime import datetime

from pydantic import BaseModel, Field


class CreateStudyBubble(BaseModel):
    name: str
    user_id: str = ""
    description: str = ""
    domains: list[str] = Field(default_factory=list)
    user_goals: list[str] = Field(default_factory=list)


class StudyBubble(CreateStudyBubble):
    id: str
    created_at: datetime


class StudyBubbleWithCount(StudyBubble):
    """A study bubble as returned by list/get — includes the daemon-computed
    note count so the client grid shows server truth, not stale local caches."""

    note_count: int = 0


class UpdateStudyBubble(BaseModel):
    """Partial update for a study bubble. Every field is optional; omitted
    fields are left unchanged. `user_id` and `id` can never be changed."""

    name: str | None = None
    description: str | None = None
    domains: list[str] | None = None
    user_goals: list[str] | None = None
