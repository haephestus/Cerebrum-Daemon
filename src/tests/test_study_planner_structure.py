"""Canonical study planner feature checks."""

from features.study_planner.api.routes import router_study_plan
from features.study_planner.repository import StudyPlanRegisterInator
from features.study_planner.service.planner import generate_study_plan
from features.study_planner.service.progress import fetch_plan_progress


def test_study_planner_canonical_owners():
    assert StudyPlanRegisterInator.__module__ == "features.study_planner.repository"
    assert generate_study_plan.__module__ == "features.study_planner.service.planner"
    assert fetch_plan_progress.__module__ == "features.study_planner.service.progress"
    assert router_study_plan.prefix == "/study_plan"
