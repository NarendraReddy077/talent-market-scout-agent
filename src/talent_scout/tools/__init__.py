"""LangChain tools for fetching job market data."""

from talent_scout.tools.adzuna import AdzunaClient, deduplicate_postings, make_adzuna_search_tool

__all__ = ["AdzunaClient", "deduplicate_postings", "make_adzuna_search_tool"]
