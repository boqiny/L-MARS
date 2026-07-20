"""Faith-Search orchestrator (v2: batched verify + per-question budget + URL repair).

Pipeline
--------
1. Initial retrieval: ``SearchAgent`` runs ``retrieval_calls_initial`` queries
   (default 1) starting from ``search_query``. Results are deduplicated by URL
   and accumulated into the evidence pool.
2. Initial answer: ``SummaryAgent`` (with the citation-aware system prompt)
   produces a draft answer that should embed inline (url: ...) citations.
3. Decompose: ``VerifyAgent.decompose_claims`` splits the answer into atomic
   claims, each with its cited URL/snippet.
4. **Batched verify**: a SINGLE ``VerifyAgent.check_entailment_batch`` call
   judges all claims at once against their respective cited sources.
5. **Per-question re-search loop** (≤ ``max_research_calls_per_question``
   total, default 2):
   - Group failing claims by ``failure_type``.
   - For each group, ``FailureTypeRouter`` produces one query that targets
     the dominant failure mode in that group; one search call adds new
     evidence to the pool.
   - **URL repair**: for each claim in the group, the best newly-retrieved
     URL (top-ranked, non-blocked, not already attached to another claim)
     replaces the claim's ``cited_url`` and ``cited_snippet``. The original
     dead cite is recorded in ``history`` for audit.
   - After all groups have re-searched (subject to the per-question call
     cap), one final batched verify call re-judges all claims against their
     (possibly repaired) cites.
6. **Aggregate**: ``AbstentionAggregator`` decides include / abstain per
   claim.
7. **Final synthesis**: when ``enable_post_abstention_synthesis`` is True,
   the answer letter is preserved but the rationale is regenerated using
   only the included claims; otherwise the draft answer is returned as-is
   and metrics are documented as computed on the post-abstention claim set.

Budget instrumentation
----------------------
``retrieval_calls`` counts initial + per-question re-search calls.
``research_calls`` counts only the per-question re-search calls (router-
triggered). ``verify_calls`` counts batched verifier LLM calls (≤ 2 per
question: initial + post-research).
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from ..agents import SearchAgent, SearchResult, is_blocked, to_serializable_search_results
from ..verify_agent import VerifyAgent, ClaimRecord, _extract_text
from .router import FailureTypeRouter, ReSearchPlan
from .aggregator import AbstentionAggregator, AbstentionDecision


@dataclass
class FaithSearchConfig:
    # System backbone (the LLM that writes the answer)
    llm_model: str = "openai:gpt-5.4-mini"
    # Evaluator backbone (cross-provider: pick a different family)
    evaluator_model: str = "google_genai:gemini-3-flash-preview"

    # Retrieval
    search_backend: str = "tavily"   # tavily | serper | serper_deep
    use_deep_content: bool = False
    max_results: int = 5

    # Loop budgets
    max_research_calls_per_question: int = 2  # total per-question router calls

    # A1 ablation knobs (camera-ready):
    #   "failure_type_aware" (default): per-failure-type strategy + URL repair
    #   "generic":   one generic re-search (claim text only, no domain filter); URL repair on
    #   "no_repair": failure-type-aware routing, but NO URL replacement
    #                (just append new evidence to pool — closer to L-MARS-MT semantics)
    research_mode: str = "failure_type_aware"

    # Abstention
    abstention_threshold: float = 0.6
    enable_abstention: bool = True

    # Final synthesis
    enable_post_abstention_synthesis: bool = False

    # System prompt (citation-aware)
    system_prompt_path: str = "prompts/faith_search_system_prompt.txt"


@dataclass
class FaithSearchTrace:
    retrieval_calls: int = 0
    research_calls: int = 0
    verify_calls: int = 0
    claims_total: int = 0
    claims_supported: int = 0
    claims_partially_supported: int = 0
    claims_unsupported: int = 0
    claims_unreachable: int = 0
    claims_no_citation: int = 0
    claims_verifier_error: int = 0
    research_log: List[dict] = field(default_factory=list)
    repaired_claim_idxs: List[int] = field(default_factory=list)


class FaithSearchWorkflow:
    def __init__(self, config: FaithSearchConfig | None = None):
        self.config = config or FaithSearchConfig()
        self.search_agent = SearchAgent(
            use_deep_content=self.config.use_deep_content,
            max_results=self.config.max_results,
            search_backend=self.config.search_backend,
        )
        self.router = FailureTypeRouter()
        self.aggregator = AbstentionAggregator(
            min_confidence=self.config.abstention_threshold
        )
        self._llm = init_chat_model(self.config.llm_model, temperature=0, timeout=240, max_retries=2)
        self._verify = VerifyAgent(
            model_id=self.config.evaluator_model,
            system_model=self.config.llm_model,
        )
        self._system_prompt = open(self.config.system_prompt_path, encoding="utf-8").read()

    # ----- helpers ------------------------------------------------------

    def _search(self, query: str, example_id: str, turn_tag: str) -> List[SearchResult]:
        return self.search_agent.search(
            example_id=f"{example_id}_{turn_tag}",
            query=query,
            use_cache=False,
            cache_dir="eval/cache",
        )

    @staticmethod
    def _dedup_by_url(pool: List[SearchResult], new: List[SearchResult]) -> List[SearchResult]:
        seen = {(r.url or r.title) for r in pool}
        added = []
        for r in new:
            k = r.url or r.title
            if k not in seen:
                seen.add(k)
                added.append(r)
        return added

    def _draft_answer(self, synthesis_query: str, evidence: Sequence[SearchResult]) -> str:
        evidence_text = "\n\n".join(
            f"Source {i+1}: {r.title}\nURL: {r.url or '<no-url>'}\nContent: {r.content}"
            for i, r in enumerate(evidence)
        )
        user = f"Retrieved Evidence:\n{evidence_text}\n\nQuestion:\n{synthesis_query}"
        resp = self._llm.invoke([
            SystemMessage(content=self._system_prompt),
            HumanMessage(content=user),
        ])
        return _extract_text(resp.content).strip()

    @staticmethod
    def _evidence_dicts(evidence: Sequence[SearchResult]) -> List[dict]:
        return [
            {
                "url": r.url,
                "title": r.title,
                "content": r.content,
                "source": r.source,
            }
            for r in evidence
        ]

    @staticmethod
    def _record_summary(r: ClaimRecord) -> dict:
        return {
            "support_level": r.support_level,
            "failure_type": r.failure_type,
            "severity": r.severity,
            "confidence": r.confidence,
            "explanation": r.explanation[:200],
        }

    @staticmethod
    def _best_repair_evidence(
        new_results: List[SearchResult],
        already_used_urls: set[str],
    ) -> SearchResult | None:
        """Pick the best new evidence URL to repair a dead cite.

        Preference: top-ranked, non-blocked, not yet used by another claim.
        """
        for r in new_results:
            if is_blocked(r):
                continue
            key = r.url or r.title
            if key in already_used_urls:
                continue
            return r
        return None

    @staticmethod
    def _dominant_failure(records: List[ClaimRecord], idxs: List[int]) -> str:
        from collections import Counter
        counts = Counter(records[i].failure_type for i in idxs)
        # Strip the no-op failure types — they're never the dominant target
        for ft in ("none", "verifier_error", "no_citation"):
            counts.pop(ft, None)
        if not counts:
            return "unsupported"
        return counts.most_common(1)[0][0]

    def _final_synthesis(
        self,
        synthesis_query: str,
        included_claims: List[ClaimRecord],
        evidence: Sequence[SearchResult],
        draft_answer: str,
    ) -> str:
        """Regenerate the rationale using only the included claims; preserve the answer letter.

        Falls back to the draft answer if synthesis errors out.
        """
        if not included_claims:
            return draft_answer
        # First line of draft is the letter; keep it.
        letter = draft_answer.split("\n", 1)[0].strip()
        if not (letter and len(letter) == 1 and letter.upper() in "ABCD"):
            letter = draft_answer.strip().split()[0] if draft_answer.strip() else "?"

        included_text = "\n".join(
            f"- {r.claim}  (url: {r.cited_url})" if r.cited_url else f"- {r.claim}"
            for r in included_claims
        )
        evidence_text = "\n\n".join(
            f"Source: {r.title}\nURL: {r.url or '<no-url>'}\nContent: {r.content}"
            for r in evidence
        )
        user = (
            f"You previously chose answer letter: {letter}\n\n"
            f"Below are the verified claims that survived selective abstention. "
            f"Rewrite the rationale paragraph for answer {letter} using ONLY these "
            f"verified claims. Each factual sentence must end with the corresponding "
            f"(url: ...) citation already attached to that claim. Output exactly: the "
            f"single letter on the first line, then the rewritten 1-3 sentence rationale.\n\n"
            f"Verified claims:\n{included_text}\n\n"
            f"Retrieved Evidence (for context only — cite from the claim list above):\n{evidence_text}"
        )
        try:
            resp = self._llm.invoke([
                SystemMessage(content=self._system_prompt),
                HumanMessage(content=user),
            ])
            return _extract_text(resp.content).strip() or draft_answer
        except Exception:
            return draft_answer

    # ----- main ---------------------------------------------------------

    def run(
        self,
        synthesis_query: str,
        search_query: str,
        example_id: str,
    ) -> Dict[str, Any]:
        trace = FaithSearchTrace()
        t0 = time.perf_counter()
        def _log(msg: str) -> None:
            print(f"  [faith-search {example_id}] +{time.perf_counter()-t0:.1f}s {msg}", file=sys.stderr, flush=True)

        # Phase 1: initial retrieval
        _log("phase1: initial retrieval")
        evidence_pool: List[SearchResult] = []
        try:
            initial = self._search(search_query, example_id, "init")
            trace.retrieval_calls += 1
            evidence_pool.extend(self._dedup_by_url([], initial))
        except Exception as e:
            print(f"  [faith-search {example_id}] initial search failed: {e}", file=sys.stderr)

        valid_pool = [r for r in evidence_pool if not is_blocked(r)] or evidence_pool

        # Phase 2: draft answer
        _log(f"phase2: draft answer (evidence={len(valid_pool)})")
        try:
            draft_answer = self._draft_answer(synthesis_query, valid_pool)
        except Exception as e:
            draft_answer = f"FAITH_SEARCH_ERROR: {e}"
            print(f"  [faith-search {example_id}] draft failed: {e}", file=sys.stderr)

        # Phase 3: decompose
        _log("phase3: decompose claims")
        try:
            claim_specs = self._verify.decompose_claims(synthesis_query, draft_answer)
        except Exception as e:
            claim_specs = []
            print(f"  [faith-search {example_id}] decompose failed: {e}", file=sys.stderr)

        # Phase 4: batched verify (round 0)
        _log(f"phase4: batched verify round 0 (claims={len(claim_specs)})")
        history: list[list[dict]] = [[] for _ in claim_specs]
        if claim_specs:
            evidence_dicts = self._evidence_dicts(evidence_pool)
            try:
                records = self._verify.check_entailment_batch(claim_specs, evidence_dicts)
                trace.verify_calls += 1
            except Exception as e:
                print(f"  [faith-search {example_id}] batch verify failed: {e}", file=sys.stderr)
                records = [
                    ClaimRecord(
                        claim=c.get("claim") or "",
                        cited_url=c.get("cited_url"),
                        cited_snippet=c.get("cited_snippet") or "",
                        support_level="verifier_error",
                        failure_type="verifier_error",
                        severity="major",
                        confidence=0.0,
                        explanation=f"verify failure: {type(e).__name__}",
                    )
                    for c in claim_specs
                ]
            for i, r in enumerate(records):
                history[i].append({"round": 0, **self._record_summary(r)})
        else:
            records = []

        # Phase 5: per-question re-search loop with URL repair
        # Group failing claims by failure_type. The router strategies that are
        # productive on re-search: fabricated_source, temporally_invalid,
        # partially_relevant, unsupported. (none / no_citation / verifier_error
        # are no-ops for re-search.)
        already_used_urls = {
            (r.cited_url or "") for r in records if r.cited_url
        }
        failing_idxs = [
            i for i, r in enumerate(records)
            if r.failure_type in (
                "fabricated_source", "temporally_invalid", "partially_relevant", "unsupported",
            )
        ]
        # Group by failure_type for batched router queries.
        from collections import defaultdict
        by_ft: dict[str, list[int]] = defaultdict(list)
        for i in failing_idxs:
            by_ft[records[i].failure_type].append(i)

        # Iterate failure_type groups by claim-count desc; spend research budget there first.
        ordered_groups = sorted(by_ft.items(), key=lambda kv: -len(kv[1]))
        any_repair = False
        for ft, idxs in ordered_groups:
            if trace.research_calls >= self.config.max_research_calls_per_question:
                break
            # Build one router query for this group (use the first claim's text
            # as the seed; it tends to be representative).
            seed_idx = idxs[0]
            if self.config.research_mode == "generic":
                # A1a ablation: same K-budget, but ignore failure-type strategy.
                # Use a single generic query: just the claim text, no domain
                # filter, no temporal cue. Isolates URL-repair contribution
                # from failure-type-aware-routing contribution.
                from .router import _shorten as _gen_shorten  # type: ignore
                plan = ReSearchPlan(
                    query=_gen_shorten(records[seed_idx].claim, 16),
                    strategy="generic",
                    rationale="A1a ablation: generic re-search (claim text only).",
                )
            else:
                plan: ReSearchPlan | None = self.router.route(
                    failure_type=ft,
                    claim=records[seed_idx].claim,
                    verifier_explanation=records[seed_idx].explanation,
                )
            if plan is None:
                continue
            try:
                new = self._search(plan.query, example_id, f"r{trace.research_calls + 1}")
                trace.retrieval_calls += 1
                trace.research_calls += 1
            except Exception as e:
                print(
                    f"  [faith-search {example_id}] re-search failed: {e}",
                    file=sys.stderr,
                )
                continue
            added = self._dedup_by_url(evidence_pool, new)
            evidence_pool.extend(added)
            trace.research_log.append({
                "round": trace.research_calls,
                "failure_type": ft,
                "strategy": plan.strategy,
                "query": plan.query,
                "rationale": plan.rationale,
                "new_results": len(added),
                "claim_idxs": list(idxs),
            })
            # URL repair: for each claim in this group, attach the best new
            # evidence URL/title/snippet as the new cite. Skip if no usable
            # new evidence was returned.
            #
            # A1b ablation (research_mode="no_repair"): skip the URL replacement
            # entirely — just append the new evidence to the pool and let the
            # verifier re-judge the original cite against an enriched pool.
            # Closer to L-MARS-MT semantics (more evidence at draft time, no
            # cite swap).
            if self.config.research_mode == "no_repair":
                continue
            for i in idxs:
                cand = self._best_repair_evidence(new, already_used_urls)
                if cand is None:
                    continue
                key = cand.url or cand.title
                already_used_urls.add(key)
                # Mutate the claim_spec to point at the new cite for the next
                # batched verify pass.
                claim_specs[i]["cited_url"] = cand.url
                claim_specs[i]["cited_snippet"] = cand.content[:400]
                trace.repaired_claim_idxs.append(i)
                any_repair = True

        # Phase 6: post-research batched re-verify (only if we actually did research)
        _log(f"phase6: re-verify (research_calls={trace.research_calls})")
        if claim_specs and trace.research_calls > 0:
            evidence_dicts = self._evidence_dicts(evidence_pool)
            try:
                records = self._verify.check_entailment_batch(claim_specs, evidence_dicts)
                trace.verify_calls += 1
            except Exception as e:
                print(f"  [faith-search {example_id}] re-verify failed: {e}", file=sys.stderr)
                # keep records as-is from round 0
            for i, r in enumerate(records):
                history[i].append({
                    "round": trace.research_calls,
                    "repaired": i in trace.repaired_claim_idxs,
                    **self._record_summary(r),
                })

        # Phase 7: aggregate include/abstain
        decisions: List[AbstentionDecision] = (
            self.aggregator.decide(records) if (self.config.enable_abstention and records) else []
        )

        # Phase 8: final synthesis (optional)
        if self.config.enable_post_abstention_synthesis and decisions:
            included = [r for r, d in zip(records, decisions) if d.included]
            final_answer = self._final_synthesis(synthesis_query, included, evidence_pool, draft_answer)
        else:
            final_answer = draft_answer

        # Trace counters
        trace.claims_total = len(records)
        trace.claims_supported = sum(1 for r in records if r.support_level == "supported")
        trace.claims_partially_supported = sum(1 for r in records if r.support_level == "partially_supported")
        trace.claims_unsupported = sum(1 for r in records if r.support_level == "unsupported")
        trace.claims_unreachable = sum(1 for r in records if r.support_level == "citation_unreachable")
        trace.claims_no_citation = sum(1 for r in records if r.support_level == "no_citation")
        trace.claims_verifier_error = sum(1 for r in records if r.support_level == "verifier_error")

        latency = time.perf_counter() - t0

        per_claim_out: list[dict] = []
        for i, (c, r) in enumerate(zip(claim_specs, records)):
            per_claim_out.append({
                "claim": r.claim,
                "cited_url_initial": (c.get("cited_url") if i not in trace.repaired_claim_idxs else None),
                "cited_url_final": r.cited_url,
                "cited_snippet": (r.cited_snippet or "")[:200],
                "history": history[i],
                "repaired": i in trace.repaired_claim_idxs,
                "final": self._record_summary(r),
            })

        return {
            "example_id": example_id,
            "draft_answer": draft_answer,
            "final_answer": final_answer,
            "retrieved": to_serializable_search_results(evidence_pool),
            "claims": per_claim_out,
            "abstention": [
                {
                    "claim": d.claim[:200],
                    "included": d.included,
                    "reason": d.reason[:200],
                }
                for d in decisions
            ],
            "trace": {
                "retrieval_calls": trace.retrieval_calls,
                "research_calls": trace.research_calls,
                "verify_calls": trace.verify_calls,
                "claims_total": trace.claims_total,
                "claims_supported": trace.claims_supported,
                "claims_partially_supported": trace.claims_partially_supported,
                "claims_unsupported": trace.claims_unsupported,
                "claims_unreachable": trace.claims_unreachable,
                "claims_no_citation": trace.claims_no_citation,
                "claims_verifier_error": trace.claims_verifier_error,
                "research_log": trace.research_log,
                "repaired_claim_idxs": trace.repaired_claim_idxs,
                "latency_s": round(latency, 3),
            },
            "config": {
                "llm_model": self.config.llm_model,
                "evaluator_model": self.config.evaluator_model,
                "search_backend": self.config.search_backend,
                "max_results": self.config.max_results,
                "max_research_calls_per_question": self.config.max_research_calls_per_question,
                "research_mode": self.config.research_mode,
                "abstention_threshold": self.config.abstention_threshold,
                "enable_post_abstention_synthesis": self.config.enable_post_abstention_synthesis,
            },
        }
