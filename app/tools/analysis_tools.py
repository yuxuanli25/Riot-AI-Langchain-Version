"""Tools for analyzing match data."""
from typing import Dict, List, Optional
from collections import Counter
from ..analysis import extract_player_stats, compute_aggregated_stats


def compute_match_stats(matches: List[dict], puuid: str) -> List[dict]:
    """
    Extract per-match statistics for a player.
    
    Returns:
        List of match stat dictionaries
    """
    match_stats = []
    for match in matches:
        stats = extract_player_stats(match, puuid)
        if stats:
            match_stats.append(stats)
    return match_stats


def compute_summary_stats(match_stats: List[dict]) -> dict:
    """
    Compute aggregated summary statistics.
    
    Returns:
        Aggregated stats dictionary
    """
    return compute_aggregated_stats(match_stats)


def select_best_games(match_stats: List[dict], top_k: int = 2) -> List[dict]:
    """
    Select the best performing games based on KDA and win.
    
    Scoring: win (+3) + kda + kill_participation/20
    """
    if not match_stats:
        return []
    
    def score(m):
        base = 3 if m["win"] else 0
        return base + m["kda"] + m["kill_participation"] / 20
    
    sorted_matches = sorted(match_stats, key=score, reverse=True)
    return sorted_matches[:top_k]


def select_worst_games(match_stats: List[dict], top_k: int = 2) -> List[dict]:
    """
    Select the worst performing games based on KDA and loss.
    
    Scoring: loss (+3) + (10 - kda) + deaths
    """
    if not match_stats:
        return []
    
    def score(m):
        base = 3 if not m["win"] else 0
        return base + (10 - min(m["kda"], 10)) + m["deaths"]
    
    sorted_matches = sorted(match_stats, key=score, reverse=True)
    return sorted_matches[:top_k]


def select_representative_games(match_stats: List[dict], top_k: int = 2) -> List[dict]:
    """
    Select representative games closest to average performance.
    
    Uses distance from average KDA and CS/min.
    """
    if not match_stats:
        return []
    
    avg_kda = sum(m["kda"] for m in match_stats) / len(match_stats)
    avg_cs = sum(m["cs_per_min"] for m in match_stats) / len(match_stats)
    
    def distance(m):
        return abs(m["kda"] - avg_kda) + abs(m["cs_per_min"] - avg_cs)
    
    sorted_matches = sorted(match_stats, key=distance)
    return sorted_matches[:top_k]


def get_role_breakdown(match_stats: List[dict]) -> Dict:
    """
    Get breakdown of performance by role.
    
    Returns:
        Dict with role -> stats mapping
    """
    role_games = {}
    for m in match_stats:
        role = m.get("role", "UNKNOWN")
        if role not in role_games:
            role_games[role] = []
        role_games[role].append(m)
    
    breakdown = {}
    for role, games in role_games.items():
        if not games:
            continue
        wins = sum(1 for g in games if g["win"])
        breakdown[role] = {
            "games": len(games),
            "wins": wins,
            "losses": len(games) - wins,
            "winrate": round(wins / len(games) * 100, 1),
            "avg_kda": round(sum(g["kda"] for g in games) / len(games), 2),
            "avg_cs_per_min": round(sum(g["cs_per_min"] for g in games) / len(games), 1),
            "avg_damage_per_min": round(sum(g["damage_per_min"] for g in games) / len(games), 0),
            "champions": list(set(g["champion"] for g in games)),
        }
    
    return breakdown


def get_champion_breakdown(match_stats: List[dict]) -> Dict:
    """
    Get breakdown of performance by champion.
    
    Returns:
        Dict with champion -> stats mapping
    """
    champ_games = {}
    for m in match_stats:
        champ = m.get("champion", "Unknown")
        if champ not in champ_games:
            champ_games[champ] = []
        champ_games[champ].append(m)
    
    breakdown = {}
    for champ, games in champ_games.items():
        if not games:
            continue
        wins = sum(1 for g in games if g["win"])
        breakdown[champ] = {
            "games": len(games),
            "wins": wins,
            "losses": len(games) - wins,
            "winrate": round(wins / len(games) * 100, 1),
            "avg_kda": round(sum(g["kda"] for g in games) / len(games), 2),
            "avg_cs_per_min": round(sum(g["cs_per_min"] for g in games) / len(games), 1),
            "avg_damage_per_min": round(sum(g["damage_per_min"] for g in games) / len(games), 0),
            "avg_kill_participation": round(sum(g["kill_participation"] for g in games) / len(games), 1),
            "roles": list(set(g["role"] for g in games)),
        }
    
    return breakdown


def filter_by_champion(match_stats: List[dict], champion: str) -> List[dict]:
    """Filter match stats to only include games on a specific champion."""
    champion_lower = champion.lower()
    return [m for m in match_stats if m["champion"].lower() == champion_lower]


def filter_by_role(match_stats: List[dict], role: str) -> List[dict]:
    """Filter match stats to only include games in a specific role."""
    role_upper = role.upper()
    role_map = {
        "TOP": ["TOP"],
        "JUNGLE": ["JUNGLE", "JG", "JNG"],
        "MID": ["MIDDLE", "MID"],
        "ADC": ["BOTTOM", "ADC", "BOT"],
        "SUPPORT": ["UTILITY", "SUPPORT", "SUP"],
    }
    valid_roles = role_map.get(role_upper, [role_upper])
    return [m for m in match_stats if m["role"].upper() in valid_roles]
