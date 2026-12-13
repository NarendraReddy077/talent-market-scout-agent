"""Deterministic market metrics aggregation, skill canonicalization, and confidence rules."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Optional

from talent_scout.schemas import (
    BatchAnalysisResult,
    ConfidenceLevel,
    EmployerCount,
    ExtractedPostingSignal,
    JobPosting,
    MergedAnalysis,
    SkillCount,
)

CONFIDENCE_THRESHOLDS_DOC = (
    "High: >= 25 relevant postings (>= 12 non-predicted pay-disclosing postings for Compensation); "
    "Medium: 8-24 relevant postings (4-11 pay-disclosing for Compensation); "
    "Low: < 8 relevant postings (< 4 pay-disclosing for Compensation)."
)

# Canonical skill alias table so parallel batches never split spelling variants.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "sql server": "SQL Server",
    "mssql": "SQL Server",
    "tsql": "T-SQL",
    "t-sql": "T-SQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "r": "R",
    "sql": "SQL",
    "nosql": "NoSQL",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "tableau": "Tableau",
    "looker": "Looker",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "PySpark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "dbt": "dbt",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "docker": "Docker",
    "terraform": "Terraform",
    "git": "Git",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "scikit learn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
    "etl": "ETL",
    "elt": "ELT",
    "pandas": "pandas",
    "numpy": "NumPy",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    "go": "Go",
    "golang": "Go",
    "scala": "Scala",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "spark sql": "Spark SQL",
    "databricks": "Databricks",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "data visualization": "Data Visualization",
    "statistics": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
}

# Approximate FX rates relative to USD for cross-currency salary normalization.
APPROX_USD_RATES: dict[str, float] = {
    "USD": 1.0,
    "INR": 84.0,
    "GBP": 0.79,
    "EUR": 0.92,
    "CAD": 1.38,
    "AUD": 1.53,
    "SGD": 1.34,
    "NZD": 1.66,
    "CHF": 0.88,
    "PLN": 4.0,
    "BRL": 5.6,
    "MXN": 19.5,
    "ZAR": 18.0,
}


def canonicalize_skill(skill: str) -> str:
    """Normalize a skill name using the alias map while preserving clean casing."""
    cleaned = " ".join(skill.strip().split())
    if not cleaned:
        return ""
    key = cleaned.lower()
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    return cleaned


def annualize_salary(amount: float, period: str) -> Optional[float]:
    """Convert hourly/monthly/annual pay into an annual figure."""
    if amount <= 0:
        return None
    if period == "annual":
        return amount
    if period == "monthly":
        return amount * 12.0
    if period == "hourly":
        return amount * 2080.0
    return None


def convert_currency(amount: float, from_curr: Optional[str], to_curr: str) -> tuple[float, bool]:
    """Convert amount between currencies using approximate FX rates.

    Returns (converted_amount, was_converted).
    """
    src = (from_curr or to_curr).upper().strip()
    dst = to_curr.upper().strip()
    if src == dst:
        return amount, False
    if src in APPROX_USD_RATES and dst in APPROX_USD_RATES:
        usd_amt = amount / APPROX_USD_RATES[src]
        return usd_amt * APPROX_USD_RATES[dst], True
    return amount, False


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def determine_confidence(dimension: str, relevant_count: int, pay_disclosed_count: int) -> ConfidenceLevel:
    """Enforce consistent confidence thresholds across all insights."""
    if dimension == "Compensation":
        if pay_disclosed_count >= 12 and relevant_count >= 15:
            return "High"
        if pay_disclosed_count >= 4:
            return "Medium"
        return "Low"
    if relevant_count >= 25:
        return "High"
    if relevant_count >= 8:
        return "Medium"
    return "Low"


def merge_batch_results(
    *,
    postings: list[JobPosting],
    batch_results: list[BatchAnalysisResult],
    target_currency: str,
) -> MergedAnalysis:
    """Deterministically merge parallel BatchAnalysisResults with source JobPostings."""
    posting_by_id: dict[str, JobPosting] = {p.posting_id: p for p in postings}
    signal_by_id: dict[str, ExtractedPostingSignal] = {}

    for batch in batch_results:
        for sig in batch.signals:
            if sig.posting_id in posting_by_id and sig.posting_id not in signal_by_id:
                signal_by_id[sig.posting_id] = sig

    # Fallback: if an LLM skipped any posting_id in a batch, include it cautiously as relevant.
    relevant_postings: list[JobPosting] = []
    filtered_out_count = 0
    for p in postings:
        sig = signal_by_id.get(p.posting_id)
        if sig is None or sig.is_relevant:
            relevant_postings.append(p)
        else:
            filtered_out_count += 1

    relevant_count = len(relevant_postings)
    recent_7d = sum(1 for p in relevant_postings if p.days_old is not None and p.days_old <= 7)
    recent_30d = sum(1 for p in relevant_postings if p.days_old is not None and p.days_old <= 30)

    employer_counter: Counter[str] = Counter()
    for p in relevant_postings:
        emp = p.company.strip()
        if emp and emp.lower() not in {"undisclosed", "confidential", "unknown", ""}:
            employer_counter[emp] += 1

    top_employers = [
        EmployerCount(employer=emp, posting_count=cnt)
        for emp, cnt in employer_counter.most_common(8)
    ]

    # Skills counted at most once per posting after canonicalization.
    skill_counter: Counter[str] = Counter()
    for p in relevant_postings:
        sig = signal_by_id.get(p.posting_id)
        if not sig:
            continue
        per_posting_skills: set[str] = set()
        for raw_skill in sig.canonical_skills:
            canon = canonicalize_skill(raw_skill)
            if canon:
                per_posting_skills.add(canon)
        for sk in per_posting_skills:
            skill_counter[sk] += 1

    top_skills = [
        SkillCount(
            skill=sk,
            posting_count=cnt,
            share_pct=round((cnt / relevant_count) * 100.0, 1) if relevant_count else 0.0,
        )
        for sk, cnt in skill_counter.most_common(15)
    ]

    # Compensation normalization (excluding Adzuna predicted-only salaries from disclosed pay)
    annual_midpoints: list[float] = []
    annual_mins: list[float] = []
    annual_maxs: list[float] = []
    salary_notes: list[str] = []
    fx_converted_count = 0
    predicted_skipped_count = 0
    hourly_converted_count = 0
    monthly_converted_count = 0

    for p in relevant_postings:
        sig = signal_by_id.get(p.posting_id)

        s_min: Optional[float] = None
        s_max: Optional[float] = None
        period = "unknown"
        curr = p.salary_currency or target_currency

        # Prefer non-predicted structured salary fields; otherwise check LLM-extracted text pay
        if (p.salary_min is not None or p.salary_max is not None) and not p.salary_is_predicted:
            s_min = p.salary_min
            s_max = p.salary_max
            period = (
                sig.detected_salary_period
                if sig and sig.detected_salary_period != "none" and p.salary_period == "unknown"
                else p.salary_period
            )
        elif sig and sig.detected_salary_period != "none" and (
            sig.detected_salary_min is not None or sig.detected_salary_max is not None
        ):
            s_min = sig.detected_salary_min
            s_max = sig.detected_salary_max
            period = sig.detected_salary_period
            curr = sig.detected_currency or curr
        elif p.salary_is_predicted and (p.salary_min is not None or p.salary_max is not None):
            predicted_skipped_count += 1
            continue

        if s_min is None and s_max is None:
            continue
        if period == "unknown" or period == "none":
            continue

        lo_val = s_min if s_min is not None else s_max
        hi_val = s_max if s_max is not None else s_min
        assert lo_val is not None and hi_val is not None

        if lo_val > hi_val:
            lo_val, hi_val = hi_val, lo_val

        ann_lo = annualize_salary(lo_val, period)
        ann_hi = annualize_salary(hi_val, period)
        if ann_lo is None or ann_hi is None:
            continue

        if period == "hourly":
            hourly_converted_count += 1
        elif period == "monthly":
            monthly_converted_count += 1

        conv_lo, did_fx_lo = convert_currency(ann_lo, curr, target_currency)
        conv_hi, did_fx_hi = convert_currency(ann_hi, curr, target_currency)
        if did_fx_lo or did_fx_hi:
            fx_converted_count += 1

        mid = (conv_lo + conv_hi) / 2.0
        annual_midpoints.append(mid)
        annual_mins.append(conv_lo)
        annual_maxs.append(conv_hi)

    if predicted_skipped_count:
        salary_notes.append(
            f"Excluded {predicted_skipped_count} Adzuna machine-predicted salaries from disclosed pay stats."
        )
    if hourly_converted_count:
        salary_notes.append(
            f"Annualized {hourly_converted_count} hourly rate postings using 2,080 hours/year."
        )
    if monthly_converted_count:
        salary_notes.append(
            f"Annualized {monthly_converted_count} monthly salary postings using 12 months/year."
        )
    if fx_converted_count:
        salary_notes.append(
            f"Converted {fx_converted_count} non-{target_currency} postings using approximate static FX rates."
        )

    pay_disclosed_count = len(annual_midpoints)
    pay_disclosure_share = (
        round(pay_disclosed_count / relevant_count, 4) if relevant_count > 0 else 0.0
    )

    sorted_mids = sorted(annual_midpoints)
    salary_median = round(statistics.median(sorted_mids), 2) if sorted_mids else None
    salary_p25 = round(_percentile(sorted_mids, 0.25), 2) if sorted_mids else None
    salary_p75 = round(_percentile(sorted_mids, 0.75), 2) if sorted_mids else None
    salary_min_obs = round(min(annual_mins), 2) if annual_mins else None
    salary_max_obs = round(max(annual_maxs), 2) if annual_maxs else None

    return MergedAnalysis(
        total_fetched=len(postings),
        relevant_count=relevant_count,
        filtered_out_count=filtered_out_count,
        recent_7d_count=recent_7d,
        recent_30d_count=recent_30d,
        top_employers=top_employers,
        target_currency=target_currency,
        pay_disclosed_count=pay_disclosed_count,
        pay_disclosure_share=pay_disclosure_share,
        salary_median_annual=salary_median,
        salary_p25_annual=salary_p25,
        salary_p75_annual=salary_p75,
        salary_min_observed=salary_min_obs,
        salary_max_observed=salary_max_obs,
        salary_notes=salary_notes,
        top_skills=top_skills,
    )
