"""LangChain toolkit combining all LoL analysis tools."""
from typing import List
from langchain_core.tools import BaseTool

from .fetch_tools import (
    get_player_info,
    fetch_player_matches,
    get_match_details,
)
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


def get_all_tools() -> List[BaseTool]:
    """Get all available tools for the LoL agent."""
    return [
        # Fetch tools
        get_player_info,
        fetch_player_matches,
        get_match_details,
        # Analysis tools
        compute_player_statistics,
        get_best_and_worst_games,
        analyze_champion_performance,
        analyze_role_performance,
        compare_champions,
        identify_weaknesses,
        identify_strengths,
        # Retrieval tools
        retrieve_match_context,
        search_match_patterns,
        get_match_narrative,
        compare_winning_vs_losing,
    ]


def get_analysis_tools() -> List[BaseTool]:
    """Get only analysis tools (for follow-up queries)."""
    return [
        compute_player_statistics,
        get_best_and_worst_games,
        analyze_champion_performance,
        analyze_role_performance,
        compare_champions,
        identify_weaknesses,
        identify_strengths,
        retrieve_match_context,
        search_match_patterns,
        get_match_narrative,
        compare_winning_vs_losing,
    ]


TOOL_DESCRIPTIONS = """
Available Tools:

**Data Fetching:**
- get_player_info: Get player's PUUID from Riot ID
- fetch_player_matches: Fetch recent match history
- get_match_details: Get details for a specific match

**Analysis:**
- compute_player_statistics: Compute comprehensive stats
- get_best_and_worst_games: Find standout performances
- analyze_champion_performance: Stats for a specific champion
- analyze_role_performance: Stats for a specific role
- compare_champions: Compare two champions side-by-side
- identify_weaknesses: Find areas for improvement
- identify_strengths: Find strong points

**Context Retrieval:**
- retrieve_match_context: Semantic search over match data
- search_match_patterns: Find specific patterns
- get_match_narrative: Get narrative for one match
- compare_winning_vs_losing: Compare win/loss patterns
"""
