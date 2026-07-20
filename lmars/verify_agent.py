"""VerifyAgent — claim-level NLI judge for legal QA citations.

Citation-quality evaluator for the Faith-Search submission (AI4Law @ ICML 2026).
Judges each atomic claim against **only its cited source**, not against arbitrary
retrieved evidence.  Emits raw counts; aggregated metrics (citation precision /
recall / F1, ALCE-strict definitions) are computed by the module-level
``citation_precision`` / ``citation_recall`` / ``citation_f1`` functions below.

This module restores the verifier referenced in earlier work and applies the
gatekeeper-recommended fixes from cross-model code review:

1. **Strict ALCE-style citation precision and recall.**  ``citation_recall`` is
   no longer "did the claim have any citation" coverage — it is
   ``supported / total_claims``, matching ALCE / Bohnet et al. 2022.
2. **Citation-attempt distinction.**  ``no_citation`` (claim had no cite at all)
   is separate from ``citation_unreachable`` (cite was given but its URL is
   absent from the retrieved evidence — i.e., fabricated or stale).  The
   unreachable case counts as a false positive in precision; no-citation does
   not.
3. **Source-attribution scoping.**  The NLI judge sees only the cited URL's
   snippet (resolved against the retrieved evidence).  Other retrieved snippets
   are not allowed to entail the claim.  This prevents "claim is supported by
   some random snippet" leakage.
4. **No-citation is labelled ``no_citation`` failure_type, not
   ``fabricated_source``** — the previous behaviour conflated the two.
5. **Verifier errors are tracked.**  A separate ``verifier_error`` failure_type
   is emitted when the LLM judge cannot return a usable JSON, so verifier
   instability does not silently inflate or deflate the metrics.
6. **Confidence parsing is robust** to non-numeric LLM output.
7. **Enum normalisation lowercases** the LLM's strings before validation
   (``"Supported"`` → ``"supported"`` instead of falling through to
   ``"unsupported"``).
8. **Histogram is safe** against unknown failure_type values.

Cross-evaluator support
-----------------------
The class takes a ``model_id`` for the evaluation pass.  To defuse evaluator
leakage when Faith-Search itself uses an LLM internally, pick a *different*
provider for the evaluator than the system's backbone:

- System gpt-5.4-mini  → Evaluator gemini-3-flash-preview
- System gemini-3-flash-preview  → Evaluator gpt-5.4-mini

Run both crosswise to report a 2x2 table; the headline metric is the
*minimum* of the two crosswise scores so a system cannot benefit from
"trained the judge to favour itself" critique.

Schema
------
Per-answer ``VerifyReport`` keys::

    question, answer,
    total_claims,
    supported_claims,
    partially_supported_claims,
    unsupported_claims,
    citation_unreachable_claims,   # NEW: cite given but URL not in evidence
    no_citation_claims,            # NEW: no cite was offered for this claim
    verifier_error_claims,         # NEW: judge could not decide
    results

Per-claim ``ClaimRecord`` keys::

    claim, cited_url, cited_snippet,
    support_level, failure_type, severity, confidence, explanation

Where::

    support_level ∈ {supported, partially_supported, unsupported,
                     citation_unreachable, no_citation, verifier_error}
    failure_type  ∈ {none, partially_relevant, unsupported,
                     fabricated_source, temporally_invalid,
                     no_citation, verifier_error}
    severity      ∈ {minor, major, critical}
    confidence    ∈ [0, 1]
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import List, Sequence

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage


SUPPORT_LEVELS = (
    "supported",
    "partially_supported",
    "unsupported",
    "citation_unreachable",
    "no_citation",
    "verifier_error",
)
FAILURE_TYPES = (
    "none",
    "partially_relevant",
    "unsupported",
    "fabricated_source",
    "temporally_invalid",
    "no_citation",
    "verifier_error",
)
SEVERITIES = ("minor", "major", "critical")


@dataclass
class ClaimRecord:
    claim: str
    cited_url: str | None
    cited_snippet: str
    support_level: str
    failure_type: str
    severity: str
    confidence: float
    explanation: str


@dataclass
class VerifyReport:
    question: str
    answer: str
    total_claims: int
    supported_claims: int
    partially_supported_claims: int
    unsupported_claims: int
    citation_unreachable_claims: int
    no_citation_claims: int
    verifier_error_claims: int
    results: List[ClaimRecord] = field(default_factory=list)
    evaluator_model: str = ""
    system_model: str = ""

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "total_claims": self.total_claims,
            "supported_claims": self.supported_claims,
            "partially_supported_claims": self.partially_supported_claims,
            "unsupported_claims": self.unsupported_claims,
            "citation_unreachable_claims": self.citation_unreachable_claims,
            "no_citation_claims": self.no_citation_claims,
            "verifier_error_claims": self.verifier_error_claims,
            "evaluator_model": self.evaluator_model,
            "system_model": self.system_model,
            "results": [
                {
                    "claim": r.claim,
                    "cited_url": r.cited_url,
                    "cited_snippet": (r.cited_snippet or "")[:400],
                    "support_level": r.support_level,
                    "failure_type": r.failure_type,
                    "severity": r.severity,
                    "confidence": r.confidence,
                    "explanation": r.explanation,
                }
                for r in self.results
            ],
        }


_DECOMPOSE_SYSTEM = """You decompose a legal answer into atomic factual claims.

Rules:
- Each atomic claim is a single, self-contained factual assertion that can be
  independently checked against a source. Do not chain multiple facts.
- Skip rhetorical sentences, conclusions, and pure restatements of the question.
- Skip claims that are obvious general background (e.g., "The IRS is a federal agency").
- For each claim, extract the citation that the source answer attaches to that
  claim (if any). The citation is a URL or a short snippet that the answer
  author offered as evidence for that specific claim.
- If the answer contains no citation for a claim, leave cited_url null and
  cited_snippet empty.

Output strict JSON: {"claims": [{"claim": str, "cited_url": str|null, "cited_snippet": str}, ...]}
"""

_VERIFY_BATCH_SYSTEM = """You are an NLI-style judge for a list of legal claims, each against ONLY its own cited source.

Each input item gives you one claim and the text of the source the answer's author cited for that claim. Decide each item INDEPENDENTLY using only that item's cited source text. DO NOT borrow evidence across items. DO NOT search beyond the cited source's text.

For each item, output:
- support_level: "supported" | "partially_supported" | "unsupported"
- failure_type: "none" | "partially_relevant" | "unsupported" | "temporally_invalid"
- severity: "minor" | "major" | "critical"
- confidence: float in [0, 1]
- explanation: <= 2 sentences

Output strict JSON of the form: {"results": [{"item": int, "support_level": ..., "failure_type": ..., "severity": ..., "confidence": ..., "explanation": ...}, ...]} with exactly one entry per item.
"""


_VERIFY_SYSTEM = """You are an NLI-style judge for a single legal claim against ONLY its cited source.

You are given:
- a claim
- the text of the cited source (this is the ONLY evidence you may use)

Decide one of:
- supported: the cited source's text entails the claim in full.
- partially_supported: cited source mentions the topic but does not entail the
  full claim (e.g., wrong scope, wrong year, partial number, related but not
  identical statement).
- unsupported: cited source exists but its text does not entail the claim.

Then classify the failure type:
- none: claim is supported.
- partially_relevant: cited source partially addresses the claim but does not
  entail the specifics.
- unsupported: cited source is on a different topic or does not address the
  claim.
- temporally_invalid: cited source addresses a different time period (prior
  year, superseded regulation, etc.) than the claim asserts.

Severity:
- minor: doctrine reasoning or background detail; would not change the answer.
- major: changes the substantive content of the answer.
- critical: cited source contradicts the claim outright.

DO NOT search beyond the cited source's text. DO NOT use any other retrieved
evidence even if you can see it. The point of citation precision is to verify
the cited source.

Output strict JSON:
{"support_level": str, "failure_type": str, "severity": str,
 "confidence": float in [0,1], "explanation": str (<= 2 sentences)}
"""


def _extract_text(content) -> str:
    """Normalise an LLM ``response.content`` into a flat string.

    OpenAI returns a string. Gemini (via langchain_google_genai) may return a
    list of structured content blocks like ``[{"type": "text", "text": "..."}]``.
    Treat both shapes uniformly.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                t = item.get("text")
                if isinstance(t, str):
                    parts.append(t)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def _json_extract(text: str) -> dict:
    """Best-effort JSON extraction from a possibly-noisy LLM output."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    if not text.startswith("{"):
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            text = m.group(0)
    return json.loads(text)


def _safe_float(x, default: float = 0.5) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if v != v:  # NaN
        return default
    return max(0.0, min(1.0, v))


def _norm_enum(value, allowed: tuple, default: str) -> str:
    if value is None:
        return default
    s = str(value).strip().lower()
    if s in allowed:
        return s
    return default


_TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "gclid", "fbclid", "mc_cid", "mc_eid", "ref", "ref_src", "ref_url",
    "_ga", "_gl",
}

_SNIPPET_MIN_LEN = 50
_SNIPPET_MIN_TOKEN_OVERLAP = 0.5  # 50% token Jaccard


def _canonical_url(url: str | None) -> tuple[str, str]:
    """Return (host_no_www, normalised_path) for an URL, or ('', '') if empty.

    Lowercases scheme and host; strips ``www.``; drops fragment; drops common
    tracking query parameters; collapses trailing slashes.  Path is kept
    case-sensitive because some legal-source URLs are path-case-sensitive,
    but trailing slashes and empty segments are normalised.
    """
    if not url:
        return ("", "")
    from urllib.parse import urlparse, parse_qsl, urlencode

    s = url.strip()
    if "://" not in s:
        s = "https://" + s
    try:
        p = urlparse(s)
    except ValueError:
        return ("", "")
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    # Normalise path: strip trailing slash, collapse `//`
    path = re.sub(r"/+", "/", p.path or "").rstrip("/")
    # Strip tracking-only query params; keep the rest in canonical order
    if p.query:
        kept = sorted(
            (k, v) for k, v in parse_qsl(p.query, keep_blank_values=False)
            if k.lower() not in _TRACKING_PARAMS
        )
        if kept:
            path = path + "?" + urlencode(kept)
    return (host, path)


def _urls_match(target: tuple[str, str], candidate: tuple[str, str]) -> bool:
    """Strict URL match: same host AND (same path OR target path is a prefix
    of candidate path under a path-component boundary).

    Examples that match:
        ("irs.gov", "/pub/irs-pdf/p17") vs ("irs.gov", "/pub/irs-pdf/p17")
        ("irs.gov", "/pub/irs-pdf/p17") vs ("irs.gov", "/pub/irs-pdf/p17/v2")

    Examples that DO NOT match (parent-domain trap):
        ("irs.gov", "/forms")           vs ("irs.gov", "/news/press")
        ("irs.gov", "")                 vs ("irs.gov", "/anything")
    """
    th, tp = target
    ch, cp = candidate
    if not th or not ch or th != ch:
        return False
    if tp == cp:
        return True
    # Allow target to be a path-component prefix of candidate (e.g. landing
    # page that resolves into a sub-page).  Reject empty-path "matches everything".
    if not tp:
        return False
    if cp.startswith(tp + "/"):
        return True
    return False


def _token_overlap(a: str, b: str) -> float:
    ta = set(re.findall(r"\w+", a.lower()))
    tb = set(re.findall(r"\w+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _snippet_match(target_snip: str, ev_content: str) -> bool:
    """Snippet fallback for cite resolution.  Requires:

    - both strings non-empty,
    - target snippet at least ``_SNIPPET_MIN_LEN`` characters,
    - either substring containment OR token-Jaccard >= _SNIPPET_MIN_TOKEN_OVERLAP.
    """
    if not target_snip or not ev_content:
        return False
    if len(target_snip) < _SNIPPET_MIN_LEN:
        return False
    a = target_snip.strip().lower()
    b = ev_content.strip().lower()
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    return _token_overlap(a, b) >= _SNIPPET_MIN_TOKEN_OVERLAP


def _find_cited_evidence(
    cited_url: str | None,
    cited_snippet: str,
    evidence: Sequence[dict],
) -> dict | None:
    """Locate the cited source inside the retrieved evidence pool.

    Resolution order:

    1. **Strict URL match** via host + normalised path (see ``_urls_match``).
       Substring matching is rejected to avoid the parent-domain trap (e.g.,
       ``irs.gov`` matching any IRS page).
    2. **Snippet fallback** with a minimum length threshold and a token-
       Jaccard floor (see ``_snippet_match``).  Empty content cannot match.

    Returns the matching evidence entry, or None if the citation cannot be
    matched to any retrieved source (i.e., the URL is fabricated/stale or
    the snippet does not appear in any retrieved content).
    """
    if not evidence:
        return None
    # 1. Strict URL match
    target = _canonical_url(cited_url)
    if target[0]:  # non-empty host
        for e in evidence:
            cand = _canonical_url(e.get("url") or e.get("link") or "")
            if _urls_match(target, cand):
                return e
    # 2. Snippet fallback
    snip = (cited_snippet or "").strip()
    if len(snip) >= _SNIPPET_MIN_LEN:
        for e in evidence:
            ev_content = (e.get("content") or e.get("snippet") or "").strip()
            if _snippet_match(snip, ev_content):
                return e
    return None


class VerifyAgent:
    """Decompose → locate cited source → NLI-entail. One LLM call per phase.

    Parameters
    ----------
    model_id : str
        LangChain model id for the evaluator (e.g., ``"openai:gpt-5.4-mini"``,
        ``"google_genai:gemini-3-flash-preview"``).  This should be **different**
        from the system backbone whose outputs are being verified, to defuse
        evaluator-leakage critique.
    system_model : str, optional
        Name of the system backbone (recorded in the report for audit).
    retries : int
        Retries on transient API or JSON-parse failure.
    """

    def __init__(
        self,
        model_id: str = "openai:gpt-5.4-mini",
        system_model: str = "",
        retries: int = 2,
        retry_backoff_s: float = 2.0,
    ):
        self.model_id = model_id
        self.system_model = system_model
        self.llm = init_chat_model(model_id, temperature=0, timeout=240, max_retries=2)
        self.retries = retries
        self.retry_backoff_s = retry_backoff_s

    # ----- LLM call helpers ----------------------------------------------

    def _llm_json(self, system: str, user: str) -> dict:
        last_exc: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                resp = self.llm.invoke(
                    [SystemMessage(content=system), HumanMessage(content=user)]
                )
                content = _extract_text(resp.content)
            except Exception as e:
                last_exc = e
                if attempt == self.retries:
                    raise
                time.sleep(self.retry_backoff_s * (2**attempt))
                continue
            try:
                return _json_extract(content)
            except json.JSONDecodeError as e:
                last_exc = e
                if attempt == self.retries:
                    raise RuntimeError(
                        f"VerifyAgent could not parse JSON: {content[:300]!r}"
                    ) from e
                user = user + (
                    "\n\nPrior output was not valid JSON. "
                    "Output STRICT JSON only, no prose, no markdown."
                )
        raise RuntimeError(f"VerifyAgent exhausted retries: {last_exc!r}")

    # ----- Phase 1: decompose --------------------------------------------

    def decompose_claims(self, question: str, answer: str) -> List[dict]:
        user = (
            f"Question:\n{question}\n\n"
            f"Answer to decompose:\n{answer}\n\n"
            f"Return STRICT JSON with a 'claims' list."
        )
        try:
            out = self._llm_json(_DECOMPOSE_SYSTEM, user)
        except Exception:
            return []  # caller treats as zero-claim answer
        claims = out.get("claims", []) or []
        normalised: List[dict] = []
        for c in claims:
            if not isinstance(c, dict):
                continue
            txt = (c.get("claim") or c.get("text") or "").strip()
            if not txt:
                continue
            normalised.append(
                {
                    "claim": txt,
                    "cited_url": (c.get("cited_url") or None) or None,
                    "cited_snippet": (c.get("cited_snippet") or "").strip(),
                }
            )
        return normalised

    # ----- Phase 2: NLI verify per claim against cited source only -------

    def check_entailment(
        self,
        claim: str,
        cited_url: str | None,
        cited_snippet: str,
        evidence: Sequence[dict],
    ) -> ClaimRecord:
        # Case 1 — no citation was offered for this claim.
        if not (cited_url or cited_snippet.strip()):
            return ClaimRecord(
                claim=claim,
                cited_url=None,
                cited_snippet="",
                support_level="no_citation",
                failure_type="no_citation",
                severity="major",
                confidence=1.0,
                explanation="No source was cited for this claim.",
            )

        # Case 2 — citation was offered but cannot be located in retrieved
        # evidence; treat as fabricated / unreachable.
        cited_evidence = _find_cited_evidence(cited_url, cited_snippet, evidence)
        if cited_evidence is None:
            return ClaimRecord(
                claim=claim,
                cited_url=cited_url,
                cited_snippet=cited_snippet,
                support_level="citation_unreachable",
                failure_type="fabricated_source",
                severity="critical",
                confidence=0.95,
                explanation=(
                    "The cited URL/snippet does not appear in the retrieved "
                    "evidence; treated as fabricated or unreachable."
                ),
            )

        # Case 3 — verify the claim against ONLY the cited source's text.
        cited_text = (
            cited_evidence.get("content")
            or cited_evidence.get("snippet")
            or cited_snippet
            or ""
        )
        cited_text = cited_text[:4000]  # bound the prompt
        cited_url_resolved = (
            cited_evidence.get("url") or cited_evidence.get("link") or cited_url or ""
        )
        cited_title = cited_evidence.get("title") or ""
        user = (
            f"Claim:\n{claim}\n\n"
            f"Cited source:\n"
            f"  Title: {cited_title}\n"
            f"  URL: {cited_url_resolved}\n"
            f"  Text:\n{cited_text}\n\n"
            f"Judge the claim against ONLY this cited source. Return STRICT JSON."
        )
        try:
            out = self._llm_json(_VERIFY_SYSTEM, user)
        except Exception as e:
            return ClaimRecord(
                claim=claim,
                cited_url=cited_url,
                cited_snippet=cited_snippet,
                support_level="verifier_error",
                failure_type="verifier_error",
                severity="major",
                confidence=0.0,
                explanation=f"Verifier error: {type(e).__name__}: {str(e)[:160]}",
            )
        # Constrain to the narrower set valid for Case 3 (cited source present).
        valid_support = ("supported", "partially_supported", "unsupported")
        valid_failure = (
            "none",
            "partially_relevant",
            "unsupported",
            "temporally_invalid",
        )
        sup = _norm_enum(out.get("support_level"), valid_support, "unsupported")
        ftype = _norm_enum(out.get("failure_type"), valid_failure, "unsupported")
        sev = _norm_enum(out.get("severity"), SEVERITIES, "major")
        conf = _safe_float(out.get("confidence"), default=0.5)
        # Sanity: if support_level is "supported" the failure_type must be "none".
        if sup == "supported":
            ftype = "none"
        return ClaimRecord(
            claim=claim,
            cited_url=cited_url,
            cited_snippet=cited_snippet,
            support_level=sup,
            failure_type=ftype,
            severity=sev,
            confidence=conf,
            explanation=(out.get("explanation") or "").strip()[:500],
        )

    # ----- Phase 2-batch: batched NLI verify per question ----------------

    def check_entailment_batch(
        self,
        claims: List[dict],
        evidence: Sequence[dict],
    ) -> List[ClaimRecord]:
        """Batched per-question NLI verification.

        ``claims`` is a list of dicts with keys ``claim``, ``cited_url``,
        ``cited_snippet`` (the same shape ``decompose_claims`` returns).
        Returns one ClaimRecord per input claim, in input order.

        Implementation:
        - Case-1 (no citation) and Case-2 (citation_unreachable) records are
          built locally without any LLM call (same as the per-claim path).
        - Case-3 (cited source resolved) claims are bundled into a single
          LLM call that returns judgments for all of them at once.
        - This collapses N LLM verify calls per question to at most 1.
        """
        if not claims:
            return []
        # Pre-resolve cite for each claim, label its case.
        prepped: list[dict] = []
        for i, c in enumerate(claims):
            claim_text = c.get("claim") or ""
            cited_url = c.get("cited_url")
            cited_snippet = c.get("cited_snippet") or ""
            if not (cited_url or cited_snippet.strip()):
                prepped.append({"i": i, "case": 1, "claim": claim_text,
                                "cited_url": None, "cited_snippet": ""})
                continue
            cited_evidence = _find_cited_evidence(cited_url, cited_snippet, evidence)
            if cited_evidence is None:
                prepped.append({"i": i, "case": 2, "claim": claim_text,
                                "cited_url": cited_url, "cited_snippet": cited_snippet})
                continue
            cited_text = (
                cited_evidence.get("content")
                or cited_evidence.get("snippet")
                or cited_snippet
                or ""
            )[:1500]
            cited_url_resolved = (
                cited_evidence.get("url") or cited_evidence.get("link") or cited_url or ""
            )
            cited_title = cited_evidence.get("title") or ""
            prepped.append({
                "i": i, "case": 3, "claim": claim_text,
                "cited_url": cited_url, "cited_snippet": cited_snippet,
                "cited_url_resolved": cited_url_resolved,
                "cited_title": cited_title,
                "cited_text": cited_text,
            })

        records: list[ClaimRecord | None] = [None] * len(claims)
        # Local fills: Case 1 and Case 2.
        for p in prepped:
            if p["case"] == 1:
                records[p["i"]] = ClaimRecord(
                    claim=p["claim"], cited_url=None, cited_snippet="",
                    support_level="no_citation", failure_type="no_citation",
                    severity="major", confidence=1.0,
                    explanation="No source was cited for this claim.",
                )
            elif p["case"] == 2:
                records[p["i"]] = ClaimRecord(
                    claim=p["claim"], cited_url=p["cited_url"], cited_snippet=p["cited_snippet"],
                    support_level="citation_unreachable", failure_type="fabricated_source",
                    severity="critical", confidence=0.95,
                    explanation=(
                        "The cited URL/snippet does not appear in the retrieved "
                        "evidence; treated as fabricated or unreachable."
                    ),
                )

        # Case 3 batch: one LLM call.
        case3 = [p for p in prepped if p["case"] == 3]
        if case3:
            blocks: list[str] = []
            for k, p in enumerate(case3):
                blocks.append(
                    f"--- Item {k} ---\n"
                    f"Claim: {p['claim']}\n"
                    f"Cited source title: {p['cited_title']}\n"
                    f"Cited source URL: {p['cited_url_resolved']}\n"
                    f"Cited source text:\n{p['cited_text']}\n"
                )
            user = (
                "Judge each item below independently. For each item, decide "
                "whether the cited source's text entails the claim. Use ONLY "
                "the cited source's text for that item. Do not borrow evidence "
                "across items.\n\n"
                + "\n".join(blocks)
                + "\n\nReturn STRICT JSON of the form:\n"
                + '{"results": [{"item": <int>, "support_level": str, '
                + '"failure_type": str, "severity": str, '
                + '"confidence": float, "explanation": str}, ...]}\n'
                + "Include exactly one entry per item, with item indices "
                + f"0..{len(case3) - 1}."
            )
            try:
                out = self._llm_json(_VERIFY_BATCH_SYSTEM, user)
                results_list = out.get("results") or []
            except Exception as e:
                # Batched call failed (typically ReadTimeout on long inputs). Fall
                # back to per-claim verify: each call is much shorter, so far
                # less likely to time out. The per-claim path uses the regular
                # check_entailment which re-resolves cite + invokes the single-
                # claim verifier prompt.
                fallback_err = f"{type(e).__name__}: {str(e)[:120]}"
                for p in case3:
                    try:
                        rec = self.check_entailment(
                            claim=p["claim"],
                            cited_url=p["cited_url"],
                            cited_snippet=p["cited_snippet"],
                            evidence=evidence,
                        )
                    except Exception as e2:
                        rec = ClaimRecord(
                            claim=p["claim"], cited_url=p["cited_url"],
                            cited_snippet=p["cited_snippet"],
                            support_level="verifier_error", failure_type="verifier_error",
                            severity="major", confidence=0.0,
                            explanation=(
                                f"Batched fail ({fallback_err}); per-claim fail: "
                                f"{type(e2).__name__}: {str(e2)[:100]}"
                            ),
                        )
                    records[p["i"]] = rec
                return [r for r in records if r is not None]

            # Map results back by "item" index.
            by_item: dict[int, dict] = {}
            for r in results_list:
                if isinstance(r, dict) and "item" in r:
                    try:
                        by_item[int(r["item"])] = r
                    except (TypeError, ValueError):
                        continue

            valid_support = ("supported", "partially_supported", "unsupported")
            valid_failure = (
                "none", "partially_relevant", "unsupported", "temporally_invalid",
            )
            for k, p in enumerate(case3):
                judgment = by_item.get(k)
                if judgment is None:
                    records[p["i"]] = ClaimRecord(
                        claim=p["claim"], cited_url=p["cited_url"],
                        cited_snippet=p["cited_snippet"],
                        support_level="verifier_error", failure_type="verifier_error",
                        severity="major", confidence=0.0,
                        explanation="Batched verifier did not return a judgment for this item.",
                    )
                    continue
                sup = _norm_enum(judgment.get("support_level"), valid_support, "unsupported")
                ftype = _norm_enum(judgment.get("failure_type"), valid_failure, "unsupported")
                sev = _norm_enum(judgment.get("severity"), SEVERITIES, "major")
                conf = _safe_float(judgment.get("confidence"), default=0.5)
                if sup == "supported":
                    ftype = "none"
                records[p["i"]] = ClaimRecord(
                    claim=p["claim"], cited_url=p["cited_url"],
                    cited_snippet=p["cited_snippet"],
                    support_level=sup, failure_type=ftype, severity=sev,
                    confidence=conf,
                    explanation=(judgment.get("explanation") or "").strip()[:500],
                )

        # Defensive: any None left becomes verifier_error.
        out_records: list[ClaimRecord] = []
        for i, r in enumerate(records):
            if r is None:
                out_records.append(ClaimRecord(
                    claim=claims[i].get("claim") or "",
                    cited_url=claims[i].get("cited_url"),
                    cited_snippet=claims[i].get("cited_snippet") or "",
                    support_level="verifier_error", failure_type="verifier_error",
                    severity="major", confidence=0.0,
                    explanation="Batched verifier path left no record.",
                ))
            else:
                out_records.append(r)
        return out_records

    # ----- End-to-end verify ---------------------------------------------

    def verify_answer(
        self,
        question: str,
        answer: str,
        evidence: Sequence[dict] | None = None,
    ) -> VerifyReport:
        evidence = list(evidence or [])
        claims = self.decompose_claims(question, answer)
        records = [
            self.check_entailment(c["claim"], c["cited_url"], c["cited_snippet"], evidence)
            for c in claims
        ]
        n = len(records)
        n_supp = sum(1 for r in records if r.support_level == "supported")
        n_part = sum(1 for r in records if r.support_level == "partially_supported")
        n_uns = sum(1 for r in records if r.support_level == "unsupported")
        n_unr = sum(1 for r in records if r.support_level == "citation_unreachable")
        n_no = sum(1 for r in records if r.support_level == "no_citation")
        n_err = sum(1 for r in records if r.support_level == "verifier_error")
        return VerifyReport(
            question=question,
            answer=answer,
            total_claims=n,
            supported_claims=n_supp,
            partially_supported_claims=n_part,
            unsupported_claims=n_uns,
            citation_unreachable_claims=n_unr,
            no_citation_claims=n_no,
            verifier_error_claims=n_err,
            results=records,
            evaluator_model=self.model_id,
            system_model=self.system_model,
        )


# -------------------------------------------------------------------------
# Aggregated metrics — strict ALCE / Bohnet et al. 2022 / CiteEval.
# Every formula is published; no custom score; no custom weighting.
# -------------------------------------------------------------------------


def _as_dict(r: VerifyReport | dict) -> dict:
    return r.to_dict() if isinstance(r, VerifyReport) else r


def citation_attempted(report: VerifyReport | dict) -> int:
    """Number of claims that attempted a citation, including unreachable cites.

    A citation_unreachable claim counts as an attempt-and-false-positive in
    precision; a no_citation claim does not count as an attempt.
    """
    r = _as_dict(report)
    return (
        r["supported_claims"]
        + r["partially_supported_claims"]
        + r["unsupported_claims"]
        + r["citation_unreachable_claims"]
    )


def citation_precision(report: VerifyReport | dict) -> float:
    """ALCE-strict citation precision.

    P_strict = supported / (supported + partially_supported + unsupported + unreachable)

    Includes citation_unreachable in the denominator as a false positive.
    Excludes no_citation (no attempt) and verifier_error (judge couldn't decide).
    """
    attempted = citation_attempted(report)
    if attempted == 0:
        return 0.0
    return _as_dict(report)["supported_claims"] / attempted


def citation_recall(report: VerifyReport | dict) -> float:
    """ALCE-strict citation recall.

    R_strict = supported / total_claims

    Asks: of all claims in the answer, how many were supported by their cited
    source.  This is NOT "did the claim have any citation" coverage — see
    citation_coverage() for that.
    """
    r = _as_dict(report)
    if r["total_claims"] == 0:
        return 0.0
    return r["supported_claims"] / r["total_claims"]


def citation_f1(report: VerifyReport | dict) -> float:
    """Harmonic mean of strict precision and strict recall."""
    p = citation_precision(report)
    r = citation_recall(report)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def citation_coverage(report: VerifyReport | dict) -> float:
    """Fraction of claims that attempted a citation (any kind, including
    unreachable).  Reported separately from recall because the two answer
    different questions: coverage = "did the system cite", recall = "did the
    cite actually support the claim"."""
    r = _as_dict(report)
    if r["total_claims"] == 0:
        return 0.0
    return citation_attempted(report) / r["total_claims"]


def citation_precision_relaxed(report: VerifyReport | dict) -> float:
    """Relaxed precision that counts partially_supported as 0.5 weight.

    Reported in the appendix as a sensitivity check; the headline number
    is the strict version above.
    """
    attempted = citation_attempted(report)
    if attempted == 0:
        return 0.0
    r = _as_dict(report)
    return (r["supported_claims"] + 0.5 * r["partially_supported_claims"]) / attempted


def failure_type_distribution(report: VerifyReport | dict) -> dict:
    """Diagnostic 5-class histogram (extended to include the new categories).

    Reported as counts only — never aggregated into a single weighted score.
    Use as a stacked-bar figure for qualitative error analysis.
    """
    r = _as_dict(report)
    counts = {ft: 0 for ft in FAILURE_TYPES}
    for rec in r.get("results", []):
        ft = rec.get("failure_type", "verifier_error")
        if ft not in counts:
            counts[ft] = 0
        counts[ft] += 1
    return counts


def verifier_error_rate(report: VerifyReport | dict) -> float:
    """Fraction of claims where the verifier could not return a usable judgment.

    Reported separately so verifier instability does not silently inflate or
    deflate the citation metrics.
    """
    r = _as_dict(report)
    if r["total_claims"] == 0:
        return 0.0
    return r["verifier_error_claims"] / r["total_claims"]
