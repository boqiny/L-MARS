"""Unit tests for `lmars.verify_agent` URL/snippet matching policy.

Covers the failure modes Codex Round 3 flagged on
``_find_cited_evidence`` before any compute is spent:

1. Exact URL match.
2. URL match under scheme / www / trailing slash / fragment / tracking-param noise.
3. Parent-domain false positive (must NOT match).
4. Snippet fallback with adequate length.
5. Empty evidence content (must NOT match anything).
6. Citation_unreachable when neither URL nor snippet matches.

Run with: `python -m pytest lmars/test_verify_agent.py -q`
"""
from __future__ import annotations

from lmars.verify_agent import (
    _canonical_url,
    _find_cited_evidence,
    _snippet_match,
    _token_overlap,
    _urls_match,
)


# -------------------------------------------------------------------------
# _canonical_url
# -------------------------------------------------------------------------


def test_canonical_url_strips_scheme_www_trailing_slash():
    assert _canonical_url("https://www.irs.gov/forms/") == ("irs.gov", "/forms")
    assert _canonical_url("http://irs.gov/forms") == ("irs.gov", "/forms")
    assert _canonical_url("IRS.gov/Forms/") == ("irs.gov", "/Forms")


def test_canonical_url_strips_fragment():
    assert _canonical_url("https://uscis.gov/h-2b#cap") == ("uscis.gov", "/h-2b")


def test_canonical_url_strips_tracking_params_keeps_real_query():
    host, path = _canonical_url(
        "https://uscis.gov/page?utm_source=google&utm_campaign=x&id=42"
    )
    assert host == "uscis.gov"
    assert path == "/page?id=42"


def test_canonical_url_collapses_double_slashes():
    assert _canonical_url("https://irs.gov//pub///irs-pdf//p17") == (
        "irs.gov",
        "/pub/irs-pdf/p17",
    )


def test_canonical_url_empty_input():
    assert _canonical_url("") == ("", "")
    assert _canonical_url(None) == ("", "")


# -------------------------------------------------------------------------
# _urls_match — strict policy
# -------------------------------------------------------------------------


def test_url_match_exact_path():
    a = ("irs.gov", "/pub/irs-pdf/p17")
    assert _urls_match(a, a)


def test_url_match_path_prefix_subpage():
    target = ("irs.gov", "/pub/irs-pdf/p17")
    candidate = ("irs.gov", "/pub/irs-pdf/p17/v2")
    assert _urls_match(target, candidate)


def test_url_match_rejects_parent_domain_trap():
    """The classic Codex-flagged false positive: bare host in target should
    NOT match every page on that host."""
    target = ("irs.gov", "")
    candidate = ("irs.gov", "/news/press-release")
    assert not _urls_match(target, candidate)


def test_url_match_rejects_unrelated_subpath():
    target = ("irs.gov", "/forms")
    candidate = ("irs.gov", "/news/press-release")
    assert not _urls_match(target, candidate)


def test_url_match_rejects_different_host():
    target = ("uscis.gov", "/h-2b")
    candidate = ("irs.gov", "/h-2b")
    assert not _urls_match(target, candidate)


def test_url_match_partial_path_string_not_enough():
    """Must use path-component boundary, not raw substring."""
    target = ("irs.gov", "/forms")
    candidate = ("irs.gov", "/forms-archive")  # /forms is a string-prefix but NOT a path-component prefix
    assert not _urls_match(target, candidate)


# -------------------------------------------------------------------------
# _snippet_match
# -------------------------------------------------------------------------


def test_snippet_match_substring_above_threshold():
    snip = "The annual H-2B numerical cap is 66,000 split equally across the fiscal year."
    content = (
        "USCIS announced that the annual H-2B numerical cap is 66,000 split equally "
        "across the fiscal year, exclusive of supplemental allocations."
    )
    assert _snippet_match(snip, content)


def test_snippet_match_token_overlap_path():
    # Snippet and content paraphrase the same fact with high token overlap
    # (~70% Jaccard); should match via the token-overlap fallback even though
    # neither is a substring of the other.
    snip = "The annual H-2B numerical cap is 66,000 split equally across the fiscal year halves."
    content = "USCIS announced the H-2B numerical cap is 66,000 split equally across the fiscal year halves for FY 2026."
    assert _snippet_match(snip, content)


def test_snippet_match_rejects_short_snippet():
    snip = "tax 2025"  # too short
    content = "Anything mentioning tax 2025 deadlines"
    assert not _snippet_match(snip, content)


def test_snippet_match_rejects_empty_content():
    """Codex-flagged: empty-string-in-anything bug."""
    snip = "The statutory annual H-2B cap is 66,000, split 33,000 / 33,000 across fiscal year."
    content = ""
    assert not _snippet_match(snip, content)


def test_snippet_match_rejects_empty_snippet():
    snip = ""
    content = "USCIS H-2B cap announcement..."
    assert not _snippet_match(snip, content)


def test_snippet_match_rejects_low_overlap_long_strings():
    snip = "The capital gains rate for tax year 2026 is 20 percent for top earners."
    content = "USCIS issued new H-2B cap guidance for fiscal year 2026 employers."
    assert not _snippet_match(snip, content)


# -------------------------------------------------------------------------
# _find_cited_evidence — end-to-end resolution
# -------------------------------------------------------------------------


def test_find_evidence_exact_url():
    evidence = [
        {"url": "https://www.irs.gov/forms/", "content": "IRS forms page"},
        {"url": "https://uscis.gov/h-2b", "content": "USCIS H-2B"},
    ]
    out = _find_cited_evidence("https://irs.gov/forms", "", evidence)
    assert out is not None and out["url"] == "https://www.irs.gov/forms/"


def test_find_evidence_unreachable_returns_none():
    evidence = [
        {"url": "https://uscis.gov/h-2b", "content": "USCIS H-2B"},
    ]
    out = _find_cited_evidence("https://fakedomain.example/p", "", evidence)
    assert out is None


def test_find_evidence_parent_domain_does_not_match():
    """The parent-domain trap must NOT resolve to any sub-page."""
    evidence = [
        {"url": "https://irs.gov/news/press-release", "content": "IRS press"},
    ]
    out = _find_cited_evidence("https://irs.gov/", "", evidence)
    assert out is None  # bare-host citation must NOT match any sub-page


def test_find_evidence_snippet_fallback():
    evidence = [
        {
            "url": "https://uscis.gov/h-2b",
            "content": (
                "USCIS confirms the annual H-2B numerical cap is 66,000 split "
                "equally across the fiscal year."
            ),
        },
    ]
    out = _find_cited_evidence(
        None,
        "The annual H-2B numerical cap is 66,000 split equally across the fiscal year.",
        evidence,
    )
    assert out is not None and out["url"] == "https://uscis.gov/h-2b"


def test_find_evidence_no_url_short_snippet_returns_none():
    evidence = [{"url": "https://uscis.gov", "content": "Something"}]
    out = _find_cited_evidence(None, "tiny", evidence)
    assert out is None


def test_find_evidence_empty_evidence_pool():
    out = _find_cited_evidence("https://irs.gov/p17", "anything", [])
    assert out is None


def test_find_evidence_empty_content_in_pool_does_not_falsely_match():
    """Critical: a snippet must NOT match an evidence entry with empty content."""
    snip = "The annual H-2B numerical cap is 66,000 split equally across the fiscal year."
    evidence = [
        {"url": "https://example.com/empty", "content": ""},
        {"url": "https://other.example/empty", "snippet": ""},
    ]
    out = _find_cited_evidence(None, snip, evidence)
    assert out is None


# -------------------------------------------------------------------------
# _token_overlap sanity
# -------------------------------------------------------------------------


def test_token_overlap_perfect():
    assert _token_overlap("foo bar baz", "baz bar foo") == 1.0


def test_token_overlap_disjoint():
    assert _token_overlap("foo bar", "alpha beta") == 0.0


def test_token_overlap_partial():
    # 2 shared / 4 union = 0.5
    assert abs(_token_overlap("foo bar", "foo bar baz qux") - 0.5) < 1e-9


if __name__ == "__main__":
    import sys, traceback

    fns = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL {fn.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"  ERROR {fn.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} tests passed")
    sys.exit(1 if failed else 0)
