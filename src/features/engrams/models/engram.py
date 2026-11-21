from pydantic import BaseModel


# ══ CROSS-REPO CONTRACT: submit models ⇄ client learning_center_api.dart ════
# These bodies are consumed by the Flutter client's EngramSyncService via
# LearningCenterApi.submit{Mcq,Flashcard,ShortQuestion,LongQuestion}. Field names
# are a wire contract — rename one and the client silently sends the wrong shape.
#
#  • attempt_id / attempted_at are CLIENT-OWNED (offline-first). The client mints
#    attempt_id (uuid4-hex-shaped nanoid) and stamps the offline answer time; the
#    daemon uses them verbatim and dedupes a replay on the id (create_attempt =
#    INSERT OR IGNORE — see attempts.py). Remove/require-differently and the
#    offline queue double-records attempts + double-enqueues LLM grading jobs.
#  • ShortQuestionResponseItem.question_index is matched against each question's
#    question_number in ai_grading (questions_by_index). It is NOT a 0-based list
#    position. The client sends question_index == question_number accordingly.
#  • mcq/flashcard return {attempt_id, is_correct?, mastery_state} SYNCHRONOUSLY;
#    short/long return {attempt_id, job_id, status:"pending_grading"} and are
#    graded async. The client branches on the presence of job_id — don't change
#    which types are sync vs async without updating the client.
# ════════════════════════════════════════════════════════════════════════════
class MCQSubmission(BaseModel):
    selected_option: str
    target_cognitive_level: int = 1
    attempt_id: str | None = None
    attempted_at: str | None = None


class FlashcardSubmission(BaseModel):
    self_rating: str
    target_cognitive_level: int = 1
    attempt_id: str | None = None
    attempted_at: str | None = None


class ShortQuestionResponseItem(BaseModel):
    question_index: int
    raw_answer: str


class ShortQuestionSubmission(BaseModel):
    responses: list[ShortQuestionResponseItem]
    target_cognitive_level: int = 1
    attempt_id: str | None = None
    attempted_at: str | None = None


class LongQuestionSubmission(BaseModel):
    raw_answer: str
    target_cognitive_level: int = 1
    attempt_id: str | None = None
    attempted_at: str | None = None


class EngramGenerationRequest(BaseModel):
    target_cognitive_level: int = 1
