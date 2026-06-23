"""LangChain tools for analyzing match data."""
import json
from typing import Optional, List
from langchain.tools import tool

from ..analysis import extract_player_stats, compute_aggregated_stats
from ..tools.analysis_tools import (
    select_best_games,
    select_worst_games,
    select_representative_games,
    get_role_breakdown,
    get_champion_breakdown,
)
from ..riot_api import load_match_from_file


def _load_matches_for_player(puuid: str, match_ids: List[str]) -> List[dict]:
    """Load match data for analysis."""
    matches = []
    for mid in match_ids:
        match = load_match_from_file(mid)
        if match:
            matches.append(match)
    return matches


def _compute_match_stats(matches: List[dict], puuid: str) -> List[dict]:
    """Compute per-match statistics."""
    stats = []
    for match in matches:
        stat = extract_player_stats(match, puuid)
        if stat:
            stats.append(stat)
    return stats


@tool
def compute_player_statistics(puuid: str, match_ids_json: str) -> str:
    """
    Compute comprehensive statistics for a player's matches.
    
    Args:
        puuid: Player's PUUID
        match_ids_json: JSON array of match IDs to analyze
    
    Returns:
        JSON with summary stats, per-match stats, and breakdowns
    """
    match_ids = json.loads(match_ids_json)
    matches = _load_matches_for_player(puuid, match_ids)
    
    if not matches:
        return json.dumps({"error": "No matches found"})
    
    match_stats = _compute_match_stats(matches, puuid)
    summary_stats = compute_aggregated_stats(match_stats)
    role_breakdown = get_role_breakdown(match_stats)
    champion_breakdown = get_champion_breakdown(match_stats)
    
    return json.dumps({
        "summary_stats": summary_stats,
        "match_count": len(match_stats),
        "role_breakdown": role_breakdown,
        "champion_breakdown": champion_breakdown,
    })


@tool
def get_best_and_worst_games(puuid: str, match_ids_json: str, top_k: int = 2) -> str:
    """
    Identify the best and worst performing games.
    
    Args:
        puuid: Player's PUUID
        match_ids_json: JSON array of match IDs
        top_k: Number of games to select for each category
    
    Returns:
        JSON with best, worst, and representative games
    """
    match_ids = json.loads(match_ids_json)
    matches = _load_matches_for_player(puuid, match_ids)
    match_stats = _compute_match_stats(matches, puuid)
    
    best = select_best_games(match_stats, top_k)
    worst = select_worst_games(match_stats, top_k)
    representative = select_representative_games(match_stats, top_k)
    
    return json.dumps({
        "best_games": best,
        "worst_games": worst,
        "representative_games": representative,
    })


@tool
def analyze_champion_performance(puuid: str, match_ids_json: str, champion: str) -> str:
    """
    Analyze performance on a specific champion.
    
    Args:
        puuid: Player's PUUID
        match_ids_json: JSON array of match IDs
        champion: Champion name to analyze
    
    Returns:
        JSON with champion-specific statistics
    """
    match_ids = json.loads(match_ids_json)
    matches = _load_matches_for_player(puuid, match_ids)
    match_stats = _compute_match_stats(matches, puuid)
    
    champ_lower = champion.lower()
    champ_games = [m for m in match_stats if m["champion"].lower() == champ_lower]
    
    if not champ_games:
        return json.dumps({"error": f"No games found on {champion}"})
    
    wins = sum(1 for g in champ_games if g["win"])
    
    return json.dumps({
        "champion": champion,
        "games": len(champ_games),
        "wins": wins,
        "losses": len(champ_games) - wins,
        "winrate": round(wins / len(champ_games) * 100, 1),
        "avg_kda": round(sum(g["kda"] for g in champ_games) / len(champ_games), 2),
        "avg_cs_per_min": round(sum(g["cs_per_min"] for g in champ_games) / len(champ_games), 1),
        "avg_damage_per_min": round(sum(g["damage_per_min"] for g in champ_games) / len(champ_games), 0),
        "avg_kill_participation": round(sum(g["kill_participation"] for g in champ_games) / len(champ_games), 1),
        "roles": list(set(g["role"] for g in champ_games)),
        "recent_games": champ_games[:5],
    })


@tool
def analyze_role_performance(puuid: str, match_ids_json: str, role: str) -> str:
    """
    Analyze performance in a specific role.
    
    Args:
        puuid: Player's PUUID
        match_ids_json: JSON array of match IDs
        role: Role to analyze (TOP, JUNGLE, MIDDLE, BOTTOM, UTILITY)
    
    Returns:
        JSON with role-specific statistics
    """
    match_ids = json.loads(match_ids_json)
    matches = _load_matches_for_player(puuid, match_ids)
    match_stats = _compute_match_stats(matches, puuid)
    
    role_map = {
        "TOP": ["TOP"],
        "JUNGLE": ["JUNGLE"],
        "MID": ["MIDDLE", "MID"],
        "MIDDLE": ["MIDDLE", "MID"],
        "ADC": ["BOTTOM", "ADC"],
        "BOTTOM": ["BOTTOM", "ADC"],
        "SUPPORT": ["UTILITY", "SUPPORT"],
        "UTILITY": ["UTILITY", "SUPPORT"],
    }
    
    valid_roles = role_map.get(role.upper(), [role.upper()])
    role_games = [m for m in match_stats if m["role"].upper() in valid_roles]
    
    if not role_games:
        return json.dumps({"error": f"No games found in {role}"})
    
    wins = sum(1 for g in role_games if g["win"])
    
    return json.dumps({
        "role": role.upper(),
        "games": len(role_games),
        "wins": wins,
        "losses": len(role_games) - wins,
        "winrate": round(wins / len(role_games) * 100, 1),
        "avg_kda": round(sum(g["kda"] for g in role_games) / len(role_games), 2),
        "avg_cs_per_min": round(sum(g["cs_per_min"] for g in role_games) / len(role_games), 1),
        "avg_damage_per_min": round(sum(g["damage_per_min"] for g in role_games) / len(role_games), 0),
        "champions_played": list(set(g["champion"] for g in role_games)),
        "recent_games": role_games[:5],
    })


@tool
def compare_champions(puuid: str, match_ids_json: str, champion1: str, champion2: str) -> str:
    """
    Compare performance between two champions.
    
    Args:
        puuid: Player's PUUID
        match_ids_json: JSON array of match IDs
        champion1: First champion name
        champion2: Second champion name
    
    Returns:
        JSON comparing stats between the two champions
    """
    match_ids = json.loads(match_ids_json)
    matches = _load_matches_for_player(puuid, match_ids)
    match_stats = _compute_match_stats(matches, puuid)
    
    def get_champ_stats(champ):
        games = [m for m in match_stats if m["champion"].lower() == champ.lower()]
        if not games:
            return None
        wins = sum(1 for g in games if g["win"])
        return {
            "champion": champ,
            "games": len(games),
            "winrate": round(wins / len(games) * 100, 1),
            "avg_kda": round(sum(g["kda"] for g in games) / len(games), 2),
            "avg_cs_per_min": round(sum(g["cs_per_min"] for g in games) / len(games), 1),
            "avg_damage_per_min": round(sum(g["damage_per_min"] for g in games) / len(games), 0),
        }
    
    stats1 = get_champ_stats(champion1)
    stats2 = get_champ_stats(champion2)
    
    return json.dumps({
        "champion1": stats1 or {"error": f"No games on {champion1}"},
        "champion2": stats2 or {"error": f"No games on {champion2}"},
        "recommendation": None,  # Agent will determine this
    })


@tool
def identify_weaknesses(puuid: str, match_ids_json: str) -> str:
    """
    Identify player's weaknesses based on match data.
    
    Args:
        puuid: Player's PUUID
        match_ids_json: JSON array of match IDs
    
    Returns:
        JSON with identified weaknesses and supporting data
    """
    match_ids = json.loads(match_ids_json)
    matches = _load_matches_for_player(puuid, match_ids)
    match_stats = _compute_match_stats(matches, puuid)
    
    if not match_stats:
        return json.dumps({"error": "No match data"})
    
    # Compute averages
    avg_deaths = sum(m["deaths"] for m in match_stats) / len(match_stats)
    avg_cs = sum(m["cs_per_min"] for m in match_stats) / len(match_stats)
    avg_vision = sum(m["vision_per_min"] for m in match_stats) / len(match_stats)
    avg_kp = sum(m["kill_participation"] for m in match_stats) / len(match_stats)
    
    # Get losses
    losses = [m for m in match_stats if not m["win"]]
    worst = select_worst_games(match_stats, 3)
    
    weaknesses = []
    
    if avg_deaths > 5:
        weaknesses.append({
            "area": "Survivability",
            "issue": f"High average deaths ({avg_deaths:.1f}/game)",
            "severity": "high" if avg_deaths > 7 else "medium"
        })
    
    if avg_cs < 6:
        weaknesses.append({
            "area": "Farming",
            "issue": f"Low CS/min ({avg_cs:.1f})",
            "severity": "high" if avg_cs < 5 else "medium"
        })
    
    if avg_vision < 0.5:
        weaknesses.append({
            "area": "Vision",
            "issue": f"Low vision score ({avg_vision:.2f}/min)",
            "severity": "medium"
        })
    
    if avg_kp < 40:
        weaknesses.append({
            "area": "Team Fighting",
            "issue": f"Low kill participation ({avg_kp:.1f}%)",
            "severity": "medium"
        })
    
    return json.dumps({
        "weaknesses": weaknesses,
        "worst_games": worst,
        "loss_count": len(losses),
        "total_games": len(match_stats),
    })


@tool
def identify_strengths(puuid: str, match_ids_json: str) -> str:
    """
    Identify player's strengths based on match data.
    
    Args:
        puuid: Player's PUUID
        match_ids_json: JSON array of match IDs
    
    Returns:
        JSON with identified strengths and supporting data
    """
    match_ids = json.loads(match_ids_json)
    matches = _load_matches_for_player(puuid, match_ids)
    match_stats = _compute_match_stats(matches, puuid)
    
    if not match_stats:
        return json.dumps({"error": "No match data"})
    
    summary = compute_aggregated_stats(match_stats)
    best = select_best_games(match_stats, 3)
    champion_breakdown = get_champion_breakdown(match_stats)
    
    # Find best champions
    best_champs = sorted(
        [(c, s) for c, s in champion_breakdown.items() if s["games"] >= 2],
        key=lambda x: (x[1]["winrate"], x[1]["avg_kda"]),
        reverse=True
    )[:3]
    
    strengths = []
    
    if summary["winrate"] > 55:
        strengths.append({
            "area": "Win Rate",
            "detail": f"Strong {summary['winrate']}% win rate",
        })
    
    if summary["average_kda"] > 3:
        strengths.append({
            "area": "KDA",
            "detail": f"Excellent {summary['average_kda']} average KDA",
        })
    
    if summary["average_cs_per_min"] > 7:
        strengths.append({
            "area": "Farming",
            "detail": f"Great CS/min ({summary['average_cs_per_min']})",
        })
    
    if best_champs:
        strengths.append({
            "area": "Champion Pool",
            "detail": f"Strong on {', '.join(c[0] for c in best_champs)}",
        })
    
    return json.dumps({
        "strengths": strengths,
        "best_games": best,
        "best_champions": [{"champion": c, **s} for c, s in best_champs],
        "summary": summary,
    })
