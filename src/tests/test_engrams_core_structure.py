"""Canonical engrams core feature checks."""

from features.engrams.core.mastery_service import MasteryRepository
from features.engrams.core.scoring import compute_stability
from features.engrams.core.types import Engram
from features.engrams.generator.engram_generator import EngramGenerator
from features.engrams.grading.ai_grading import GradingPipelineInput
from features.engrams.grading.context_retrieval import retrieve_grading_context
from features.engrams.grading.worker import WorkerLoop
from features.engrams.scheduler.scheduler import compute_schedule
from features.engrams.storage.vector_store import VectorStore


def test_engrams_core_canonical_owners():
    for obj, owner in (
        (MasteryRepository, "features.engrams.core.mastery_service"),
        (compute_stability, "features.engrams.core.scoring"),
        (Engram, "features.engrams.core.types"),
        (EngramGenerator, "features.engrams.generator.engram_generator"),
        (GradingPipelineInput, "features.engrams.grading.ai_grading"),
        (retrieve_grading_context, "features.engrams.grading.context_retrieval"),
        (WorkerLoop, "features.engrams.grading.worker"),
        (compute_schedule, "features.engrams.scheduler.scheduler"),
        (VectorStore, "features.engrams.storage.vector_store"),
    ):
        assert obj.__module__ == owner
