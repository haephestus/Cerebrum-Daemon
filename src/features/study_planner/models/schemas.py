"""
Study plan response-format schemas.

Moved from cerebrum_core/constants.py so the study_planner feature owns
the wire shapes it produces. cerebrum_core.constants re-exports both
names for legacy import sites.
"""

# ---------------------------------------------------------------------
# PHASE_WEEKS_SCHEMA — response_format schema for the week-generation call
# ---------------------------------------------------------------------

PHASE_WEEKS_SCHEMA = {
    "type": "object",
    "properties": {
        "weeks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "week_number": {
                        "type": "integer",
                        "description": "Absolute week number from plan start, 1-indexed.",
                    },
                    "focus_summary": {
                        "type": "string",
                        "description": "One-line theme for the week, e.g. 'CRISPR delivery mechanisms + first pipeline test'.",
                    },
                    "topics": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Topic strings this week covers. MUST reuse an "
                            "existing topic string from the provided "
                            "topic_mastery context where the subject matter "
                            "genuinely matches — only mint a new topic string "
                            "for material that has no existing coverage."
                        ),
                    },
                    "days": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "day_of_week": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": 6,
                                    "description": "0=Monday .. 6=Sunday.",
                                },
                                "tasks": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "label": {"type": "string"},
                                            "task_type": {
                                                "type": "string",
                                                "enum": [
                                                    "study",
                                                    "practice",
                                                    "build",
                                                    "review",
                                                    "milestone_check",
                                                ],
                                            },
                                            "topic": {
                                                "type": ["string", "null"],
                                                "description": (
                                                    "Required (non-null) for "
                                                    "practice/review tasks — "
                                                    "these auto-complete off "
                                                    "engram activity under this "
                                                    "topic. Null for build/"
                                                    "milestone_check, which are "
                                                    "manually marked done."
                                                ),
                                            },
                                            "target_minutes": {"type": "integer"},
                                            "source_hint": {
                                                "type": ["string", "null"],
                                                "description": (
                                                    "Why this task exists — cite "
                                                    "the mastery gap or "
                                                    "misconception it addresses "
                                                    "if one was provided in "
                                                    "context, else null."
                                                ),
                                            },
                                        },
                                        "required": [
                                            "label",
                                            "task_type",
                                            "target_minutes",
                                        ],
                                    },
                                },
                            },
                            "required": ["day_of_week", "tasks"],
                        },
                    },
                },
                "required": ["week_number", "focus_summary", "topics", "days"],
            },
        }
    },
    "required": ["weeks"],
}

STUDY_PLAN_SCHEMA = {
    "type": "object",
    "required": [
        "plan_overview",
        "phases",
        "weekly_rhythm",
        "regional_opportunity_map",
        "success_metrics",
        "immediate_next_actions",
    ],
    "properties": {
        "plan_overview": {
            "type": "object",
            "required": [
                "target_role",
                "total_duration_months",
                "starting_position",
                "guiding_principle",
            ],
            "properties": {
                "target_role": {"type": "string"},
                "total_duration_months": {"type": "integer"},
                "starting_position": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["domain", "readiness_pct", "notes"],
                        "properties": {
                            "domain": {"type": "string"},
                            "readiness_pct": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": 100,
                            },
                            "notes": {"type": "string"},
                        },
                    },
                },
                "guiding_principle": {"type": "string"},
            },
        },
        "phases": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "phase_id",
                    "phase_label",
                    "month_range",
                    "theme",
                    "tracks",
                    "milestone",
                ],
                "properties": {
                    "phase_id": {"type": "integer"},
                    "phase_label": {"type": "string"},
                    "month_range": {"type": "string"},
                    "theme": {"type": "string"},
                    "tracks": {
                        "type": "object",
                        "required": [
                            "income",
                            "technical_skill",
                            "domain_knowledge",
                            "project",
                        ],
                        "properties": {
                            "income": {
                                "type": "object",
                                "required": ["roles", "target_range"],
                                "properties": {
                                    "roles": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                    "target_range": {"type": "string"},
                                },
                            },
                            "technical_skill": {
                                "type": "object",
                                "required": ["focus_areas"],
                                "properties": {
                                    "focus_areas": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                },
                            },
                            "domain_knowledge": {
                                "type": "object",
                                "required": ["focus_areas", "self_test"],
                                "properties": {
                                    "focus_areas": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                    "self_test": {"type": "string"},
                                },
                            },
                            "project": {
                                "type": "object",
                                "required": ["name", "description", "requirements"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "description": {"type": "string"},
                                    "requirements": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                },
                            },
                        },
                    },
                    "milestone": {"type": "string"},
                },
            },
        },
        "weekly_rhythm": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["day_or_block", "focus", "description"],
                "properties": {
                    "day_or_block": {"type": "string"},
                    "focus": {"type": "string"},
                    "description": {"type": "string"},
                },
            },
        },
        "success_metrics": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["month_marker", "checkpoint", "is_binary_check"],
                "properties": {
                    "month_marker": {"type": "string"},
                    "checkpoint": {"type": "string"},
                    "is_binary_check": {"type": "boolean"},
                },
            },
        },
        "immediate_next_actions": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
}
