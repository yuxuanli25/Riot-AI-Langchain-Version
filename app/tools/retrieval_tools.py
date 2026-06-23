"""Tools for RAG retrieval operations with semantic chunking and reranking."""
from typing import List, Dict, Optional, Tuple
from ..rag import MatchRAG, match_to_document, match_to_semantic_chunks, build_rag_context


def build_match_documents(matches: List[dict], puuid: str) -> List[str]:
    """
    Convert matches into readable text documents.
    
    Returns:
        List of document strings
    """
    documents = []
    for match in matches:
        doc = match_to_document(match, puuid)
        if doc:
            documents.append(doc)
    return documents


def retrieve_match_context(
    query: str,
    matches: List[dict],
    puuid: str,
    top_k: int = 5,
    use_rerank: bool = True,
    filter_champion: Optional[str] = None,
    filter_role: Optional[str] = None,
) -> List[str]:
    """
    Index matches and retrieve relevant context for a query.
    
    Uses semantic chunking and optional LLM reranking for better results.
    
    Args:
        query: Search query
        matches: List of match JSONs
        puuid: Player's PUUID
        top_k: Number of results to return
        use_rerank: Whether to use LLM reranking (default: True)
        filter_champion: Optional champion name to filter by
        filter_role: Optional role to filter by
    
    Returns:
        List of relevant document chunks
    """
    rag = MatchRAG()
    rag.index_matches(matches, puuid)
    
    # Build filter metadata
    filter_metadata = {}
    if filter_champion:
        filter_metadata["champion"] = filter_champion
    if filter_role:
        filter_metadata["role"] = filter_role.upper()
    
    return rag.retrieve(
        query, 
        n_results=top_k,
        use_rerank=use_rerank,
        filter_metadata=filter_metadata if filter_metadata else None
    )


def retrieve_match_context_with_scores(
    query: str,
    matches: List[dict],
    puuid: str,
    top_k: int = 5,
    use_rerank: bool = True,
) -> List[Tuple[str, float, Dict]]:
    """
    Retrieve match context with relevance scores and metadata.
    
    Returns:
        List of (document, score, metadata) tuples
    """
    rag = MatchRAG()
    rag.index_matches(matches, puuid)
    return rag.retrieve_with_scores(query, n_results=top_k, use_rerank=use_rerank)


def retrieve_supporting_evidence(
    query: str,
    session_data: Dict,
    top_k: int = 3
) -> List[str]:
    """
    Retrieve supporting evidence from session data for follow-up queries.
    
    Uses previously computed match stats and selected matches.
    """
    evidence = []
    
    match_stats = session_data.get("match_stats", [])
    selected_matches = session_data.get("selected_matches", {})
    
    query_lower = query.lower()
    
    # Determine which matches to use based on query
    if "best" in query_lower or "good" in query_lower or "strength" in query_lower:
        best_games = selected_matches.get("best_games", [])
        for game in best_games[:top_k]:
            evidence.append(format_match_evidence(game, "Best Game"))
    
    elif "worst" in query_lower or "bad" in query_lower or "weakness" in query_lower:
        worst_games = selected_matches.get("worst_games", [])
        for game in worst_games[:top_k]:
            evidence.append(format_match_evidence(game, "Worst Game"))
    
    elif "typical" in query_lower or "average" in query_lower or "representative" in query_lower:
        rep_games = selected_matches.get("representative_games", [])
        for game in rep_games[:top_k]:
            evidence.append(format_match_evidence(game, "Representative Game"))
    
    else:
        # Default: return recent games
        for game in match_stats[:top_k]:
            evidence.append(format_match_evidence(game, "Recent Game"))
    
    return evidence


def format_match_evidence(match_stat: dict, label: str = "Game") -> str:
    """Format a match stat dict into readable evidence text."""
    return (
        f"[{label}] {match_stat['champion']} ({match_stat['role']}): "
        f"{'Win' if match_stat['win'] else 'Loss'}, "
        f"KDA: {match_stat['kills']}/{match_stat['deaths']}/{match_stat['assists']} ({match_stat['kda']}), "
        f"CS/min: {match_stat['cs_per_min']}, "
        f"Dmg/min: {match_stat['damage_per_min']}, "
        f"KP: {match_stat['kill_participation']}%"
    )


def build_context_from_stats(
    summary_stats: dict,
    match_stats: List[dict],
    selected_matches: Dict,
    role_breakdown: Dict = None,
    champion_breakdown: Dict = None,
) -> str:
    """
    Build a structured context string from computed stats.
    More efficient than using full match JSON.
    """
    lines = []
    
    # Summary statistics
    lines.append("## Summary Statistics")
    lines.append(f"- Total Games: {summary_stats.get('total_matches', 0)}")
    lines.append(f"- Win Rate: {summary_stats.get('winrate', 0)}%")
    lines.append(f"- Average KDA: {summary_stats.get('average_kda', 0)}")
    lines.append(f"- Average CS/min: {summary_stats.get('average_cs_per_min', 0)}")
    lines.append(f"- Average Damage/min: {summary_stats.get('average_damage_per_min', 0)}")
    lines.append(f"- Average Kill Participation: {summary_stats.get('average_kp', 0)}%")
    
    most_played = summary_stats.get("most_played_champions", [])
    if most_played:
        champs = ", ".join(f"{c[0]} ({c[1]})" for c in most_played[:3])
        lines.append(f"- Most Played Champions: {champs}")
    
    # Best games
    best_games = selected_matches.get("best_games", [])
    if best_games:
        lines.append("\n## Best Games")
        for g in best_games:
            lines.append(format_match_evidence(g, "Best"))
    
    # Worst games
    worst_games = selected_matches.get("worst_games", [])
    if worst_games:
        lines.append("\n## Worst Games")
        for g in worst_games:
            lines.append(format_match_evidence(g, "Worst"))
    
    # Role breakdown
    if role_breakdown:
        lines.append("\n## Role Breakdown")
        for role, stats in role_breakdown.items():
            lines.append(f"- {role}: {stats['games']} games, {stats['winrate']}% WR, {stats['avg_kda']} KDA")
    
    # Champion breakdown
    if champion_breakdown:
        lines.append("\n## Champion Breakdown (Top 5)")
        sorted_champs = sorted(champion_breakdown.items(), key=lambda x: x[1]["games"], reverse=True)[:5]
        for champ, stats in sorted_champs:
            lines.append(f"- {champ}: {stats['games']} games, {stats['winrate']}% WR, {stats['avg_kda']} KDA")
    
    return "\n".join(lines)


def get_filtered_context(
    matches: List[dict],
    puuid: str,
    query: str,
    champion: Optional[str] = None,
    role: Optional[str] = None,
    use_rerank: bool = True
) -> str:
    """
    Get RAG context with optional champion/role filtering.
    
    This is useful for champion-specific or role-specific analysis.
    """
    return build_rag_context(
        matches=matches,
        puuid=puuid,
        query=query,
        use_rerank=use_rerank,
        filter_champion=champion,
        filter_role=role
    )
