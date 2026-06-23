"""LangChain tools for RAG retrieval."""
import json
from typing import Optional, List
from langchain.tools import tool

from ..rag import MatchRAG, create_semantic_chunks
from ..riot_api import load_match_from_file


def _load_matches(match_ids: List[str]) -> List[dict]:
    """Load match data from cache."""
    matches = []
    for mid in match_ids:
        match = load_match_from_file(mid)
        if match:
            matches.append(match)
    return matches


@tool
def retrieve_match_context(
    query: str,
    puuid: str,
    match_ids_json: str,
    top_k: int = 5,
    champion_filter: Optional[str] = None,
    role_filter: Optional[str] = None,
) -> str:
    """
    Retrieve relevant match context using semantic search with reranking.
    
    Args:
        query: The search query (e.g., "Why am I losing on Jinx?")
        puuid: Player's PUUID
        match_ids_json: JSON array of match IDs
        top_k: Number of results to return
        champion_filter: Optional champion name to filter by
        role_filter: Optional role to filter by
    
    Returns:
        JSON with relevant match context chunks
    """
    match_ids = json.loads(match_ids_json)
    matches = _load_matches(match_ids)
    
    if not matches:
        return json.dumps({"error": "No matches found"})
    
    # Initialize RAG and index matches
    rag = MatchRAG()
    rag.index_matches(matches, puuid)
    
    # Build filter metadata
    filter_metadata = {}
    if champion_filter:
        filter_metadata["champion"] = champion_filter
    if role_filter:
        role_map = {
            "TOP": "TOP",
            "JUNGLE": "JUNGLE",
            "MID": "MIDDLE",
            "MIDDLE": "MIDDLE",
            "ADC": "BOTTOM",
            "BOTTOM": "BOTTOM",
            "SUPPORT": "UTILITY",
            "UTILITY": "UTILITY",
        }
        filter_metadata["role"] = role_map.get(role_filter.upper(), role_filter)
    
    # Retrieve with semantic search + reranking
    docs = rag.retrieve(
        query=query,
        top_k=top_k,
        use_rerank=True,
        rerank_candidates=top_k * 3,
        filter_metadata=filter_metadata if filter_metadata else None,
    )
    
    return json.dumps({
        "query": query,
        "chunk_count": len(docs),
        "chunks": docs,
        "filters_applied": filter_metadata,
    })


@tool
def search_match_patterns(
    query: str,
    puuid: str,
    match_ids_json: str,
    section_type: Optional[str] = None,
) -> str:
    """
    Search for specific patterns in match data.
    
    Args:
        query: What pattern to search for (e.g., "games where I had high deaths")
        puuid: Player's PUUID
        match_ids_json: JSON array of match IDs
        section_type: Optional section to search (overview, performance, combat, objectives)
    
    Returns:
        JSON with matching patterns and context
    """
    match_ids = json.loads(match_ids_json)
    matches = _load_matches(match_ids)
    
    if not matches:
        return json.dumps({"error": "No matches found"})
    
    rag = MatchRAG()
    rag.index_matches(matches, puuid)
    
    filter_metadata = {}
    if section_type:
        filter_metadata["section_type"] = section_type
    
    docs = rag.retrieve(
        query=query,
        top_k=8,
        use_rerank=True,
        filter_metadata=filter_metadata if filter_metadata else None,
    )
    
    return json.dumps({
        "query": query,
        "pattern_count": len(docs),
        "patterns": docs,
    })


@tool
def get_match_narrative(match_id: str, puuid: str) -> str:
    """
    Get a narrative description of a specific match.
    
    Args:
        match_id: The match ID
        puuid: Player's PUUID
    
    Returns:
        JSON with narrative chunks for the match
    """
    match = load_match_from_file(match_id)
    if not match:
        return json.dumps({"error": f"Match {match_id} not found"})
    
    chunks = create_semantic_chunks(match, puuid)
    if not chunks:
        return json.dumps({"error": "Could not extract match data"})
    
    return json.dumps({
        "match_id": match_id,
        "champion": chunks[0].champion,
        "role": chunks[0].role,
        "win": chunks[0].win,
        "kda": chunks[0].kda,
        "sections": [
            {
                "type": c.section_type,
                "content": c.text
            }
            for c in chunks
        ]
    })


@tool
def compare_winning_vs_losing(puuid: str, match_ids_json: str) -> str:
    """
    Compare patterns between winning and losing games.
    
    Args:
        puuid: Player's PUUID
        match_ids_json: JSON array of match IDs
    
    Returns:
        JSON comparing winning and losing game patterns
    """
    match_ids = json.loads(match_ids_json)
    matches = _load_matches(match_ids)
    
    if not matches:
        return json.dumps({"error": "No matches found"})
    
    winning_chunks = []
    losing_chunks = []
    
    for match in matches:
        chunks = create_semantic_chunks(match, puuid)
        if chunks:
            if chunks[0].win:
                winning_chunks.extend(chunks)
            else:
                losing_chunks.extend(chunks)
    
    # Get performance chunks for comparison
    winning_perf = [c for c in winning_chunks if c.section_type == "performance"]
    losing_perf = [c for c in losing_chunks if c.section_type == "performance"]
    
    if winning_perf:
        avg_win_kda = sum(c.kda for c in winning_perf) / len(winning_perf)
    else:
        avg_win_kda = 0
    
    if losing_perf:
        avg_lose_kda = sum(c.kda for c in losing_perf) / len(losing_perf)
    else:
        avg_lose_kda = 0
    
    return json.dumps({
        "winning_games": len(set(c.match_id for c in winning_chunks)),
        "losing_games": len(set(c.match_id for c in losing_chunks)),
        "avg_winning_kda": round(avg_win_kda, 2),
        "avg_losing_kda": round(avg_lose_kda, 2),
        "winning_samples": [c.text for c in winning_perf[:2]],
        "losing_samples": [c.text for c in losing_perf[:2]],
    })
