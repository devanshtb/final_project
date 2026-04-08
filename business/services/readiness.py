"""
readiness.py
────────────
Japan Market Readiness Score — a composite business-oriented score
that answers: "How ready is this product to sell in Japan?"

Three weighted components pulled from the app's existing feature outputs:

  Component              Weight   Source
  ─────────────────────────────────────────────────────────────────
  Compliance             50 pts   compliance_reports (all checks)
  Competitive Position   30 pts   bench_report (percentile + metrics)
  Label Quality          20 pts   suggestions list (penalty per issue)

Final score: 0–100. Letter grade A–F. Sub-scores shown per component.

Business interpretation:
  90–100  A   Ready to submit to Japanese retailer / distributor
  75–89   B   Minor fixes needed before launch
  60–74   C   Moderate label or compliance work required
  45–59   D   Significant barriers — legal or market issues
  0–44    F   Major violations — cannot legally sell without correction
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class ReadinessComponent:
    name:        str
    score:       int          # 0 to max_score
    max_score:   int
    grade:       str          # A / B / C / D / F
    status:      str          # one-line verdict
    breakdown:   List[str]    # bullet points shown under the component


@dataclass
class ReadinessReport:
    overall_score:  int           # 0–100
    letter_grade:   str           # A / B / C / D / F
    headline:       str           # e.g. "Ready for Japanese market"
    sub_headline:   str           # e.g. "2 compliance issues need fixing"
    components:     List[ReadinessComponent]
    top_actions:    List[str]     # top 3 things to fix, for the header card


# ── helpers ────────────────────────────────────────────────────────────────

def _letter(score: int, max_score: int) -> str:
    pct = score / max_score * 100 if max_score else 0
    if pct >= 90: return "A"
    if pct >= 75: return "B"
    if pct >= 60: return "C"
    if pct >= 45: return "D"
    return "F"


def _overall_letter(score: int) -> str:
    if score >= 90: return "A"
    if score >= 75: return "B"
    if score >= 60: return "C"
    if score >= 45: return "D"
    return "F"


# ── Component 1: Compliance (50 pts) ───────────────────────────────────────

def _compliance_component(compliance_reports: Dict[str, Any]) -> ReadinessComponent:
    """
    Score based on all compliance checks combined.

    Weights within the 50 pts:
      - Each ERROR   : -8 pts  (hard legal blockers)
      - Each WARNING : -3 pts  (should-fix issues)
      - N/A checks   : neutral (don't penalise for inapplicable standards)

    Starts from 50, floors at 0.
    """
    MAX = 50
    deductions = 0
    breakdown  = []
    top_actions = []

    for key, report in compliance_reports.items():
        if report.not_applicable:
            breakdown.append(f"· {report.standard} — N/A (not applicable to this product)")
            continue

        errors   = [i for i in report.issues if i.severity == "error"]
        warnings = [i for i in report.issues if i.severity == "warning"]
        n_pass   = len(report.passed_checks)

        if not errors and not warnings:
            breakdown.append(f"✓ {report.standard} — passed ({n_pass} checks)")
        else:
            for e in errors:
                deductions += 8
                breakdown.append(f"✗ {report.standard} [{e.code}] — {e.message[:80]}…")
                top_actions.append(f"Fix {e.code}: {e.message[:60]}…")
            for w in warnings:
                deductions += 3
                breakdown.append(f"⚠ {report.standard} [{w.code}] — {w.message[:80]}…")

    score = max(0, MAX - deductions)

    if score == MAX:
        status = "All compliance checks passed — no legal blockers"
    elif score >= 38:
        status = "Minor compliance issues — fixable before launch"
    elif score >= 25:
        status = "Moderate compliance gaps — label revision required"
    else:
        status = "Critical violations — product cannot be sold in Japan as-is"

    return ReadinessComponent(
        name="Compliance (法令適合性)",
        score=score,
        max_score=MAX,
        grade=_letter(score, MAX),
        status=status,
        breakdown=breakdown,
    ), top_actions


# ── Component 2: Competitive Position (30 pts) ─────────────────────────────

def _competitive_component(bench_report: Dict[str, Any]) -> ReadinessComponent:
    """
    Score based on benchmarking percentile and metric comparisons.

    Maps percentile → pts out of 30:
      percentile ≥ 70  → 30 pts  (market leader territory)
      percentile ≥ 50  → 22 pts  (competitive)
      percentile ≥ 35  → 15 pts  (below average)
      percentile < 35  → 8  pts  (significantly behind)

    If benchmarking unavailable → neutral 15 pts.
    """
    MAX = 30

    if "error" in bench_report or not bench_report:
        return ReadinessComponent(
            name="Competitive Position (競合比較)",
            score=15,
            max_score=MAX,
            grade="C",
            status="Benchmarking unavailable — score estimated at midpoint",
            breakdown=["· Could not compare against category peers"],
        ), []

    pct        = bench_report.get("percentile", 50)
    strengths  = bench_report.get("strengths",  [])
    weaknesses = bench_report.get("weaknesses", [])
    category   = bench_report.get("category_label", "Unknown category")
    n_better   = bench_report.get("better_than_avg_count", 0)
    n_total    = bench_report.get("total_metrics", 1)
    top_actions = []

    if pct >= 70:
        score = 30
    elif pct >= 50:
        score = 22
    elif pct >= 35:
        score = 15
    else:
        score = 8

    breakdown = [
        f"· Category: {category}",
        f"· Better than average on {n_better}/{n_total} metrics ({pct}% score)",
    ]
    if strengths:
        breakdown.append(f"✓ Strengths: {', '.join(strengths)}")
    if weaknesses:
        breakdown.append(f"⚠ Behind avg: {', '.join(weaknesses)}")
        for w in weaknesses[:2]:
            top_actions.append(f"Improve {w} to match category average")

    if score >= 25:
        status = f"Strong market position — better than {pct}% of {category} products"
    elif score >= 15:
        status = f"Competitive — room to improve on {len(weaknesses)} metric(s)"
    else:
        status = f"Below average — significant reformulation recommended"

    return ReadinessComponent(
        name="Competitive Position (競合比較)",
        score=score,
        max_score=MAX,
        grade=_letter(score, MAX),
        status=status,
        breakdown=breakdown,
    ), top_actions


# ── Component 3: Label Quality (20 pts) ────────────────────────────────────

def _label_quality_component(suggestions) -> ReadinessComponent:
    """
    Score based on improvement suggestions generated.

    Penalises:
      - Each HIGH priority suggestion   : -5 pts
      - Each MEDIUM priority suggestion : -2 pts
      - LOW priority suggestions        : no penalty (nice-to-have)

    Caps at 20, floors at 0.
    Compliance-category suggestions already penalised in Component 1
    so we exclude them here to avoid double-counting.
    """
    MAX = 20
    deductions = 0
    breakdown  = []
    top_actions = []

    # Only score Reformulation + Positioning suggestions here
    # Compliance suggestions are already captured in Component 1
    non_compliance = [s for s in suggestions if s.category != "Compliance"]
    compliance_sug = [s for s in suggestions if s.category == "Compliance"]

    for s in non_compliance:
        if s.priority == "high":
            deductions += 5
            breakdown.append(f"✗ [HIGH] {s.title}")
            top_actions.append(s.title)
        elif s.priority == "medium":
            deductions += 2
            breakdown.append(f"⚠ [MED]  {s.title}")
        else:
            breakdown.append(f"· [LOW]  {s.title}")

    if compliance_sug:
        breakdown.append(
            f"· {len(compliance_sug)} compliance suggestion(s) counted in Component 1"
        )

    if not non_compliance:
        breakdown.append("✓ No reformulation or positioning issues detected")

    score = max(0, MAX - deductions)

    if score == MAX:
        status = "Label and product profile — no improvements needed"
    elif score >= 15:
        status = f"{len(non_compliance)} minor improvement(s) identified"
    elif score >= 10:
        status = f"{len(non_compliance)} suggestions — medium-effort improvements available"
    else:
        status = f"Multiple high-priority improvements needed before launch"

    return ReadinessComponent(
        name="Label & Product Quality (品質・表示)",
        score=score,
        max_score=MAX,
        grade=_letter(score, MAX),
        status=status,
        breakdown=breakdown,
    ), top_actions


# ── Public API ──────────────────────────────────────────────────────────────

def compute_readiness(
    compliance_reports: Dict[str, Any],
    bench_report: Dict[str, Any],
    suggestions: list,
    bench_confirmed: bool = False,
) -> ReadinessReport:
    """
    Compute the Japan Market Readiness Score from the three feature outputs.

    bench_confirmed: True only when the user has explicitly run the benchmark
    by selecting a category card. If False, competitive position is shown as
    pending (neutral 15/30) regardless of the quick-bench result.
    """
    comp1, actions1 = _compliance_component(compliance_reports)
    comp2, actions2 = _competitive_component(bench_report) if bench_confirmed else (
        ReadinessComponent(
            name="Competitive Position (競合比較)",
            score=15,
            max_score=30,
            grade="C",
            status="⏳ Run the benchmark in the Competitive Benchmarking tab to score this section",
            breakdown=["· Select a category card and confirm label basis to get your competitive score"],
        ), []
    )
    comp3, actions3 = _label_quality_component(suggestions)

    overall = comp1.score + comp2.score + comp3.score  # max 100

    grade = _overall_letter(overall)

    # Top 3 priority actions (compliance first, then competitive, then label)
    all_actions = actions1 + actions2 + actions3
    top_actions = all_actions[:3] if all_actions else ["No critical actions required"]

    # Headline
    headlines = {
        "A": ("Ready for Japanese Market", "Product meets legal and market standards"),
        "B": ("Nearly Market-Ready", "Minor fixes needed before launch"),
        "C": ("Moderate Work Required", "Label or compliance revision recommended"),
        "D": ("Significant Barriers", "Legal or market issues must be resolved"),
        "F": ("Not Market-Ready", "Critical violations — cannot legally sell in Japan"),
    }
    headline, sub_headline = headlines[grade]

    # Customise sub-headline with specific counts
    n_errors = sum(
        1 for r in compliance_reports.values()
        for i in r.issues if i.severity == "error"
        and not r.not_applicable
    )
    if n_errors > 0:
        sub_headline = (
            f"{n_errors} legal violation(s) must be fixed before market entry"
        )
    elif comp1.score == 50 and comp2.score >= 22:
        sub_headline = "Compliance clear — focus on competitive positioning"

    return ReadinessReport(
        overall_score=overall,
        letter_grade=grade,
        headline=headline,
        sub_headline=sub_headline,
        components=[comp1, comp2, comp3],
        top_actions=top_actions,
    )