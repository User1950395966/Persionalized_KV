"""Predeclared analysis-only semantic signatures for the five primary tasks."""

TASK_SIGNATURES = {
    "LaMP-1": {
        "output_space": "closed",
        "generation_horizon": "short",
        "personalization_target": "topical_preference",
        "evidence_locality": "localized",
        "constraint_fragility": "high",
    },
    "LaMP-2": {
        "output_space": "closed",
        "generation_horizon": "short",
        "personalization_target": "topical_and_content_preference",
        "evidence_locality": "mixed_localized",
        "constraint_fragility": "high",
    },
    "LaMP-3": {
        "output_space": "bounded",
        "generation_horizon": "short",
        "personalization_target": "preference_calibration",
        "evidence_locality": "distributed",
        "constraint_fragility": "high",
    },
    "LaMP-5": {
        "output_space": "open",
        "generation_horizon": "medium",
        "personalization_target": "mixed_style_and_content",
        "evidence_locality": "distributed_mixed",
        "constraint_fragility": "medium",
    },
    "LaMP-7": {
        "output_space": "open",
        "generation_horizon": "medium",
        "personalization_target": "style",
        "evidence_locality": "distributed",
        "constraint_fragility": "medium",
    },
}


def task_signature_rows() -> list[dict]:
    return [{"task": task, **values, "analysis_descriptor_only": True} for task, values in TASK_SIGNATURES.items()]
