"""Tests for deterministic market aggregation, skill merging, and confidence rules."""

from __future__ import annotations

from talent_scout.analysis import determine_confidence, merge_batch_results
from talent_scout.schemas import (
    BatchAnalysisResult,
    ExtractedPostingSignal,
    JobPosting,
)


def test_merge_batch_results_canonicalizes_skills_and_normalizes_salaries():
    postings = [
        # Annual USD posting
        JobPosting(
            posting_id="p1",
            title="Data Analyst",
            company="Alpha Inc",
            location="Austin, TX",
            days_old=3,
            salary_min=80000,
            salary_max=100000,
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=False,
        ),
        # Hourly USD posting ($50/hr -> $104,000/yr)
        JobPosting(
            posting_id="p2",
            title="BI Analyst",
            company="Alpha Inc",
            location="Austin, TX",
            days_old=10,
            salary_min=50,
            salary_max=50,
            salary_currency="USD",
            salary_period="hourly",
            salary_is_predicted=False,
        ),
        # Adzuna predicted-only posting (should be excluded from disclosed pay stats)
        JobPosting(
            posting_id="p3",
            title="Product Analyst",
            company="Beta Co",
            location="Austin, TX",
            days_old=5,
            salary_min=110000,
            salary_max=130000,
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=True,
        ),
        # Irrelevant posting filtered out by batch analysis
        JobPosting(
            posting_id="p4",
            title="Warehouse Associate",
            company="Gamma Logistics",
            location="Austin, TX",
            days_old=2,
        ),
    ]

    # Split across 2 parallel batch results with variant spellings ("Postgres" vs "PostgreSQL")
    batches = [
        BatchAnalysisResult(
            batch_index=0,
            total_in_batch=2,
            signals=[
                ExtractedPostingSignal(
                    posting_id="p1",
                    is_relevant=True,
                    canonical_skills=["Postgres", "postgresql", "Python", "MS Excel"],
                ),
                ExtractedPostingSignal(
                    posting_id="p2",
                    is_relevant=True,
                    canonical_skills=["PostgreSQL", "PowerBI", "SQL"],
                ),
            ],
        ),
        BatchAnalysisResult(
            batch_index=1,
            total_in_batch=2,
            signals=[
                ExtractedPostingSignal(
                    posting_id="p3",
                    is_relevant=True,
                    canonical_skills=["SQL", "Tableau", "Excel"],
                ),
                ExtractedPostingSignal(
                    posting_id="p4",
                    is_relevant=False,
                    relevance_reason="Not a data analyst role",
                    canonical_skills=["Forklift"],
                ),
            ],
        ),
    ]

    merged = merge_batch_results(
        postings=postings,
        batch_results=batches,
        target_currency="USD",
    )

    assert merged.total_fetched == 4
    assert merged.relevant_count == 3
    assert merged.filtered_out_count == 1
    assert merged.recent_7d_count == 2  # p1 (3d) and p3 (5d), p4 was filtered out
    assert merged.recent_30d_count == 3

    # Alpha Inc has 2 relevant postings
    assert merged.top_employers[0].employer == "Alpha Inc"
    assert merged.top_employers[0].posting_count == 2

    # Disclosed pay: p1 ($90k mid) and p2 ($104k mid); p3 excluded as predicted
    assert merged.pay_disclosed_count == 2
    assert merged.pay_disclosure_share == round(2 / 3, 4)
    assert merged.salary_median_annual == 97000.0
    assert merged.salary_p25_annual == 93500.0
    assert merged.salary_p75_annual == 100500.0

    # Skills: Postgres + PostgreSQL merged and counted once for p1 and once for p2 -> 2
    skills_map = {s.skill: s.posting_count for s in merged.top_skills}
    assert skills_map["PostgreSQL"] == 2
    assert skills_map["Excel"] == 2
    assert skills_map["Power BI"] == 1
    assert "Forklift" not in skills_map


def test_confidence_thresholds():
    assert determine_confidence("Demand & Volume", 30, 5) == "High"
    assert determine_confidence("Demand & Volume", 12, 5) == "Medium"
    assert determine_confidence("Demand & Volume", 4, 4) == "Low"

    assert determine_confidence("Compensation", 30, 12) == "High"
    assert determine_confidence("Compensation", 30, 5) == "Medium"
    assert determine_confidence("Compensation", 30, 2) == "Low"
