from modules.grounding import check_quote, ground_findings, norm, quote_coverage

CONTRACT = (
    "12.1 Limitation of Liability. IN NO EVENT SHALL EITHER PARTY BE LIABLE FOR ANY INDIRECT, "
    "INCIDENTAL OR CONSEQUENTIAL DAMAGES. The Supplier’s aggregate liability shall not exceed "
    "the fees paid in the twelve (12) months preceding the claim. "
    "13.2 This Agreement shall automatically renew for successive one-year terms unless either "
    "party gives ninety (90) days’ written notice of non-renewal."
)
TEXT = norm(CONTRACT)


def test_verbatim_quote_ignores_case_punctuation_and_curly_quotes():
    q = "the supplier's aggregate liability shall not exceed the fees paid in the twelve (12) months"
    assert quote_coverage(q, TEXT) == 1.0
    assert check_quote(q, TEXT)["status"] == "verbatim"


def test_one_changed_word_is_near_verbatim():
    q = "The Supplier's total liability shall not exceed the fees paid in the twelve (12) months preceding the claim"
    r = check_quote(q, TEXT)
    assert r["status"] == "near_verbatim"
    assert 0.9 <= r["coverage"] < 1.0


def test_invented_quote_is_not_found():
    q = "The Supplier shall pay an initial franchise fee of $25,000 and 5% of gross sales"
    assert check_quote(q, TEXT)["status"] == "not_found"


def test_short_quote_is_rejected():
    assert check_quote("the Supplier", TEXT)["status"] == "too_short"
    assert check_quote("", TEXT)["status"] == "too_short"


def test_elided_quote_checks_every_segment():
    good = "This Agreement shall automatically renew ... ninety (90) days' written notice of non-renewal"
    assert check_quote(good, TEXT)["status"] == "verbatim"
    # second half invented -> the weakest segment decides
    bad = "This Agreement shall automatically renew ... thirty days notice by email to the customer"
    assert check_quote(bad, TEXT)["status"] == "not_found"


def test_ground_findings_splits_kept_and_dropped():
    findings = [
        {"issue": "auto_renewal", "quote": "shall automatically renew for successive one-year terms"},
        {"issue": "liability_cap", "quote": "liability is capped at one dollar for all claims whatsoever"},
        {"issue": "no_quote"},
    ]
    kept, dropped = ground_findings(findings, CONTRACT)
    assert [f["issue"] for f in kept] == ["auto_renewal"]
    assert [f["issue"] for f in dropped] == ["liability_cap", "no_quote"]
    assert kept[0]["grounding"]["status"] == "verbatim"
    assert findings[0].get("grounding") is None  # inputs are not mutated
