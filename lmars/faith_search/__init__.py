"""Faith-Search: claim-targeted iterative retrieval with failure-type-aware re-search.

Public API:
    FaithSearchWorkflow — end-to-end orchestrator
    FailureTypeRouter   — maps verifier failure_type to a re-search strategy
    AbstentionAggregator — claim-level selective abstention with K-budget

Module shape mirrors ``lmars.workflow.LMarsWorkflow`` so that downstream
``eval/`` runners can drop Faith-Search in alongside L-MARS multi-turn at
matched retrieval budget.
"""
from .workflow import FaithSearchConfig, FaithSearchWorkflow
from .router import FailureTypeRouter
from .aggregator import AbstentionAggregator, AbstentionDecision

__all__ = [
    "FaithSearchConfig",
    "FaithSearchWorkflow",
    "FailureTypeRouter",
    "AbstentionAggregator",
    "AbstentionDecision",
]
