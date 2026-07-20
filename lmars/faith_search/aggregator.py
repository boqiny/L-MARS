"""Selective abstention aggregator.

After the per-claim verify-then-re-search loop has run for at most ``K``
rounds per claim, decide whether each claim is included in the final answer
or abstained.

Abstention policy
-----------------
A claim is **abstained** if, after K retries, its verifier report does not
clear ``min_confidence`` AND its support_level is in
``{unsupported, citation_unreachable, verifier_error}``.

A claim is **included** if its support_level is ``supported`` or
``partially_supported`` and confidence ≥ ``min_confidence``.

The policy is deliberately simple — abstention is not an aggregated weighted
score; it is a per-claim binary decision based on a single confidence
threshold.  The threshold is reported as a hyperparameter and a sweep over
thresholds drives the precision-coverage curve.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from ..verify_agent import ClaimRecord


@dataclass
class AbstentionDecision:
    claim: str
    cited_url: str | None
    cited_snippet: str
    included: bool
    reason: str
    final_record: ClaimRecord


class AbstentionAggregator:
    """Per-claim include/abstain decision after the re-search loop terminates."""

    def __init__(self, min_confidence: float = 0.6):
        self.min_confidence = float(min_confidence)

    def decide(self, final_records: List[ClaimRecord]) -> List[AbstentionDecision]:
        return [self._decide_one(r) for r in final_records]

    def _decide_one(self, r: ClaimRecord) -> AbstentionDecision:
        if r.support_level in ("supported", "partially_supported") and r.confidence >= self.min_confidence:
            return AbstentionDecision(
                claim=r.claim,
                cited_url=r.cited_url,
                cited_snippet=r.cited_snippet,
                included=True,
                reason=(
                    f"included: support_level={r.support_level}, "
                    f"confidence={r.confidence:.2f} >= threshold={self.min_confidence:.2f}"
                ),
                final_record=r,
            )
        return AbstentionDecision(
            claim=r.claim,
            cited_url=r.cited_url,
            cited_snippet=r.cited_snippet,
            included=False,
            reason=(
                f"abstained: support_level={r.support_level}, "
                f"failure_type={r.failure_type}, "
                f"confidence={r.confidence:.2f}"
            ),
            final_record=r,
        )

    @staticmethod
    def split(decisions: List[AbstentionDecision]) -> Tuple[List[AbstentionDecision], List[AbstentionDecision]]:
        """Return (included, abstained) lists."""
        inc = [d for d in decisions if d.included]
        abs_ = [d for d in decisions if not d.included]
        return inc, abs_
