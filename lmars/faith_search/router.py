"""Failure-type-aware re-search router.

Maps a ``failure_type`` from ``VerifyAgent`` to a re-search query strategy
that does not change the K-budget (per Codex matched-budget requirement).

Each strategy reformulates the search query based on what went wrong, but
the system does not get extra retrieval calls — the K-budget bound is
enforced by ``FaithSearchWorkflow``.

Strategies
----------
- ``fabricated_source``: cite was unreachable.  Re-query with primary-authority
  filter (.gov, court opinions, federal register) to displace the bad cite.
- ``temporally_invalid``: source addresses wrong time period.  Re-query with
  date-bounded constraint (e.g., "FY 2026", "as of 2026", "current").
- ``unsupported``: cite exists but does not address the claim.  Reformulate
  around the *evidence gap* the verifier identified in its explanation.
- ``partially_relevant``: cite addresses topic but not specifics.  Expand
  query with the specific element missing (number, date, jurisdiction).
- ``no_citation``: claim had no cite — original retrieval missed.  Use the
  claim text directly as the query (different from the original question).
- ``verifier_error``: judge couldn't decide.  Don't re-search; mark for
  abstention or human review.
- ``none``: claim is supported, no re-search needed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


_AUTH_DOMAINS = (
    "site:.gov",
    "site:supremecourt.gov",
    "site:uscourts.gov",
    "site:federalregister.gov",
    "site:congress.gov",
    "site:law.cornell.edu",  # LII
)


@dataclass
class ReSearchPlan:
    query: str
    strategy: str  # one of the failure_type names + "none"
    rationale: str  # one-sentence why


class FailureTypeRouter:
    """Stateless router: failure_type + claim + verifier_explanation → ReSearchPlan."""

    def route(
        self,
        failure_type: str,
        claim: str,
        verifier_explanation: str = "",
    ) -> Optional[ReSearchPlan]:
        ft = (failure_type or "").strip().lower()
        # ``none`` and ``verifier_error`` are no-ops by design.
        # ``no_citation`` is also a no-op: the failure is in the answer (no
        # cite was offered) not in retrieval — re-searching does not change
        # the verdict because the claim still has cited_url=None.  The
        # workflow handles missing cites by improving the answer-time prompt;
        # adding more retrieved evidence does not retroactively cite a claim.
        if ft in ("none", "verifier_error", "no_citation"):
            return None
        if ft == "fabricated_source":
            return self._fabricated_source(claim)
        if ft == "temporally_invalid":
            return self._temporally_invalid(claim, verifier_explanation)
        if ft == "partially_relevant":
            return self._partially_relevant(claim, verifier_explanation)
        if ft == "unsupported":
            return self._unsupported(claim, verifier_explanation)
        if ft == "no_citation":
            return self._no_citation(claim)
        # Unknown failure type: treat as unsupported.
        return self._unsupported(claim, verifier_explanation)

    # --- strategy implementations ---------------------------------------

    @staticmethod
    def _fabricated_source(claim: str) -> ReSearchPlan:
        # Force authoritative-domain bias.  Take the first ~14 words of the
        # claim and append a domain restriction to one government / court source.
        keywords = _shorten(claim, 14)
        # Use OR of authoritative-domain restrictions; a search backend that
        # supports multiple ``site:`` filters via OR will route properly,
        # otherwise it degrades to plain search with the domain hint inline.
        domain_filter = " OR ".join(_AUTH_DOMAINS[:3])
        return ReSearchPlan(
            query=f"{keywords} ({domain_filter})",
            strategy="fabricated_source",
            rationale=(
                "Original cite was unreachable / fabricated; restricting to "
                "authoritative .gov / court / federal-register sources."
            ),
        )

    @staticmethod
    def _temporally_invalid(claim: str, hint: str) -> ReSearchPlan:
        # Look for a year in the claim or in the verifier's explanation.
        year = _first_year(claim) or _first_year(hint)
        keywords = _shorten(claim, 14)
        if year:
            return ReSearchPlan(
                query=f"{keywords} {year} effective",
                strategy="temporally_invalid",
                rationale=(
                    f"Cited source covered the wrong time period; "
                    f"adding date constraint ({year} effective)."
                ),
            )
        return ReSearchPlan(
            query=f"{keywords} current 2026",
            strategy="temporally_invalid",
            rationale=(
                "Cited source covered the wrong time period; "
                "adding 'current 2026' temporal cue."
            ),
        )

    @staticmethod
    def _partially_relevant(claim: str, hint: str) -> ReSearchPlan:
        # Expand with up to two missing-element keywords identified by the
        # verifier in its explanation.
        missing = _extract_missing_specifics(claim, hint)
        if missing:
            return ReSearchPlan(
                query=f"{_shorten(claim, 12)} {missing}",
                strategy="partially_relevant",
                rationale=(
                    "Cited source partially addressed the claim; expanding "
                    f"query with the missing element: {missing}."
                ),
            )
        return ReSearchPlan(
            query=f"{_shorten(claim, 14)} specific provision",
            strategy="partially_relevant",
            rationale=(
                "Cited source partially addressed the claim; expanding "
                "query for a more specific provision."
            ),
        )

    @staticmethod
    def _unsupported(claim: str, hint: str) -> ReSearchPlan:
        # Reformulate the query around the verifier-identified evidence gap.
        gap = _extract_evidence_gap(hint)
        if gap:
            return ReSearchPlan(
                query=f"{gap} {_shorten(claim, 8)}",
                strategy="unsupported",
                rationale=(
                    f"Cited source did not address the claim; "
                    f"reformulating around the evidence gap: {gap}."
                ),
            )
        return ReSearchPlan(
            query=_shorten(claim, 16),
            strategy="unsupported",
            rationale=(
                "Cited source did not address the claim; reformulating to "
                "the claim text directly."
            ),
        )

    @staticmethod
    def _no_citation(claim: str) -> ReSearchPlan:
        return ReSearchPlan(
            query=_shorten(claim, 16),
            strategy="no_citation",
            rationale=(
                "No citation was offered; querying with claim text directly "
                "to attempt recovery."
            ),
        )


# --- helpers ----------------------------------------------------------------


def _shorten(text: str, max_words: int) -> str:
    words = re.findall(r"\S+", text or "")
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words])


def _first_year(text: str) -> str:
    m = re.search(r"\b(19|20|21)\d{2}\b", text or "")
    return m.group(0) if m else ""


def _extract_missing_specifics(claim: str, hint: str) -> str:
    """Best-effort extraction of a missing element from the verifier hint.

    The verifier's ``explanation`` field is free-text; we look for cues like
    "missing X", "no specific X", "does not specify Y" and return up to ~10
    words of the named missing element.
    """
    if not hint:
        return ""
    patterns = [
        r"missing (?:the )?([^.;,]{3,80})",
        r"does not specify ([^.;,]{3,80})",
        r"no specific ([^.;,]{3,80})",
        r"without (?:the )?([^.;,]{3,80})",
        r"absent ([^.;,]{3,80})",
    ]
    for p in patterns:
        m = re.search(p, hint, re.IGNORECASE)
        if m:
            return _shorten(m.group(1).strip(), 10)
    return ""


def _extract_evidence_gap(hint: str) -> str:
    """Pull a free-text gap description from the verifier hint."""
    if not hint:
        return ""
    for sentinel in ("does not address", "does not mention", "does not entail"):
        if sentinel in hint.lower():
            tail = hint.lower().split(sentinel, 1)[1]
            tail = tail.strip().strip(".:; ")
            return _shorten(tail, 10)
    return ""
