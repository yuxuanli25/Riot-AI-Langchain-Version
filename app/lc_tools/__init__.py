"""LangChain tools for LoL analysis."""
from .fetch_tools import get_player_info, fetch_player_matches, get_match_details
from .analysis_tools import (
    compute_player_statistics,
    get_best_and_worst_games,
    analyze_champion_performance,
    analyze_role_performance,
    compare_champions,
    identify_weaknesses,
    identify_strengths,
)
from .retrieval_tools import (
    retrieve_match_context,
    search_match_patterns,
    get_match_narrative,
    compare_winning_vs_losing,
)
from .toolkit import get_all_tools, get_analysis_tools, TOOL_DESCRIPTIONS

__all__ = [
    # Fetch
    "get_player_info",
    "fetch_player_matches",
    "get_match_details",
    # Analysis
    "compute_player_statistics",
    "get_best_and_worst_games",
    "analyze_champion_performance",
    "analyze_role_performance",
    "compare_champions",
    "identify_weaknesses",
    "identify_strengths",
    # Retrieval
    "retrieve_match_context",
    "search_match_patterns",
    "get_match_narrative",
    "compare_winning_vs_losing",
    # Toolkit
    "get_all_tools",
    "get_analysis_tools",
    "TOOL_DESCRIPTIONS",
]
