"""
Quote grounding: is a quoted passage really in the contract?

Shared by the CUAD evaluation (evaluation/run_eval.py) and the negotiation agent's guardrail,
so "verbatim" means the same thing in the published metrics and in the app.
"""

import re
from difflib import SequenceMatcher
from typing import Dict, List, Tuple

MIN_QUOTE_WORDS = 4          # shorter "quotes" (e.g. "the Company") prove nothing
NEAR_VERBATIM = 0.9          # coverage at or above this is near-verbatim (e.g. one changed word)


def norm(s: str) -> str:
    """Lowercase, straighten curly quotes, drop punctuation, collapse whitespace."""
    s = s.lower().replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


def quote_coverage(quote: str, text_norm: str) -> float:
    """Fraction of the quote covered by its longest contiguous match in the contract (1.0 = verbatim).
    text_norm must already be norm()-ed."""
    q = norm(quote)
    if not q:
        return 0.0
    if q in text_norm:
        return 1.0
    # longest common block, then check a window around it for near-verbatim matches
    m = SequenceMatcher(None, text_norm, q, autojunk=False).find_longest_match(0, len(text_norm), 0, len(q))
    start = max(0, m.a - m.b - 20)
    window = text_norm[start:start + len(q) + 40]
    blocks = SequenceMatcher(None, window, q, autojunk=False).get_matching_blocks()
    return round(sum(b.size for b in blocks) / len(q), 4)


def check_quote(quote: str, text_norm: str) -> Dict:
    """
    Classify one quote against the contract:
      "verbatim"      found exactly (after normalization)
      "near_verbatim" >= 90% covered by one passage (kept, but flagged for the reviewer)
      "too_short"     fewer than MIN_QUOTE_WORDS words
      "not_found"     not in the contract (dropped)
    Elided quotes ("a ... b") are checked segment by segment; the weakest segment decides.
    """
    quote = (quote or "").strip()
    if len(norm(quote).split()) < MIN_QUOTE_WORDS:
        return {"status": "too_short", "coverage": 0.0}
    segments = [s for s in re.split(r"\s*(?:\.\.\.|…)\s*", quote) if len(norm(s).split()) >= 2] or [quote]
    coverage = min(quote_coverage(s, text_norm) for s in segments)
    if coverage >= 1.0:
        status = "verbatim"
    elif coverage >= NEAR_VERBATIM:
        status = "near_verbatim"
    else:
        status = "not_found"
    return {"status": status, "coverage": coverage}


def ground_findings(findings: List[Dict], contract_text: str, quote_key: str = "quote") -> Tuple[List[Dict], List[Dict]]:
    """
    Split findings into (kept, dropped). Each finding gets a "grounding" dict.
    Kept: verbatim or near-verbatim quotes. Dropped: missing, too short or not found.
    """
    text_norm = norm(contract_text)
    kept, dropped = [], []
    for f in findings:
        g = check_quote(f.get(quote_key, ""), text_norm)
        f = {**f, "grounding": g}
        (kept if g["status"] in ("verbatim", "near_verbatim") else dropped).append(f)
    return kept, dropped
