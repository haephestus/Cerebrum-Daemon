"""
database.planner
============================================
Composition root for this feature's persistence: _RepositoryBase
(connection/schema plumbing) plus the plans, phases, metrics and weeks
mixins. Canonical import path:

    from database.planner import StudyPlanRegisterInator

The old `database.planner` path is a compatibility shim. The on-disk DB
name (registry/study_plan_registry.db) and table names are unchanged —
only the Python module layout moved.
"""

from __future__ import annotations

from ._base import _RepositoryBase
from .metrics import MetricsMixin
from .phases import PhasesMixin
from .plans import PlansMixin
from .weeks import WeeksMixin


class StudyPlanRegisterInator(
    _RepositoryBase, PlansMixin, PhasesMixin, MetricsMixin, WeeksMixin
):
    """Full study-plan registry: plans, phases, success metrics, and the
    densified weekly/daily task layer, all backed by
    registry/study_plan_registry.db."""

    pass
