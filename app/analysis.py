from collections import Counter
from typing import Optional, List, Tuple


def extract_player_stats(match: dict, puuid: str) -> Optional[dict]:
    """Extract the target player's stats from a match."""
    info = match.get("info", {})
    participants = info.get("participants", [])
    
    for p in participants:
        if p.get("puuid") == puuid:
            game_duration_minutes = info.get("gameDuration", 1) / 60
            if game_duration_minutes < 0.1:
                game_duration_minutes = 1
            
            kills = p.get("kills", 0)
            deaths = p.get("deaths", 0)
            assists = p.get("assists", 0)
            
            kda = (kills + assists) / max(deaths, 1)
            
            team_id = p.get("teamId")
            team_kills = sum(
                t.get("kills", 0) for t in participants 
                if t.get("teamId") == team_id
            )
            kill_participation = (kills + assists) / max(team_kills, 1)
            
            total_cs = p.get("totalMinionsKilled", 0) + p.get("neutralMinionsKilled", 0)
            cs_per_min = total_cs / game_duration_minutes
            
            gold_per_min = p.get("goldEarned", 0) / game_duration_minutes
            
            total_damage = p.get("totalDamageDealtToChampions", 0)
            damage_per_min = total_damage / game_duration_minutes
            
            vision_score = p.get("visionScore", 0)
            vision_per_min = vision_score / game_duration_minutes
            
            team_damage = sum(
                t.get("totalDamageDealtToChampions", 0) for t in participants
                if t.get("teamId") == team_id
            )
            damage_share = total_damage / max(team_damage, 1)
            
            return {
                "match_id": match.get("metadata", {}).get("matchId", "unknown"),
                "champion": p.get("championName", "Unknown"),
                "role": p.get("teamPosition", "UNKNOWN"),
                "win": p.get("win", False),
                "kills": kills,
                "deaths": deaths,
                "assists": assists,
                "kda": round(kda, 2),
                "kill_participation": round(kill_participation * 100, 1),
                "cs": total_cs,
                "cs_per_min": round(cs_per_min, 1),
                "gold_per_min": round(gold_per_min, 0),
                "damage_per_min": round(damage_per_min, 0),
                "vision_per_min": round(vision_per_min, 2),
                "damage_share": round(damage_share * 100, 1),
                "game_duration_minutes": round(game_duration_minutes, 1),
            }
    
    return None


def compute_aggregated_stats(match_stats: List[dict]) -> dict:
    """Compute aggregated statistics over all matches."""
    if not match_stats:
        return {}
    
    total_matches = len(match_stats)
    wins = sum(1 for m in match_stats if m["win"])
    
    champion_counts = Counter(m["champion"] for m in match_stats)
    role_counts = Counter(m["role"] for m in match_stats if m["role"] != "UNKNOWN")
    
    avg_kda = sum(m["kda"] for m in match_stats) / total_matches
    avg_kp = sum(m["kill_participation"] for m in match_stats) / total_matches
    avg_cs_per_min = sum(m["cs_per_min"] for m in match_stats) / total_matches
    avg_gold_per_min = sum(m["gold_per_min"] for m in match_stats) / total_matches
    avg_damage_per_min = sum(m["damage_per_min"] for m in match_stats) / total_matches
    avg_vision_per_min = sum(m["vision_per_min"] for m in match_stats) / total_matches
    avg_damage_share = sum(m["damage_share"] for m in match_stats) / total_matches
    
    return {
        "total_matches": total_matches,
        "wins": wins,
        "losses": total_matches - wins,
        "winrate": round((wins / total_matches) * 100, 1),
        "average_kda": round(avg_kda, 2),
        "average_kp": round(avg_kp, 1),
        "average_cs_per_min": round(avg_cs_per_min, 1),
        "average_gold_per_min": round(avg_gold_per_min, 0),
        "average_damage_per_min": round(avg_damage_per_min, 0),
        "average_vision_per_min": round(avg_vision_per_min, 2),
        "average_damage_share": round(avg_damage_share, 1),
        "most_played_champions": champion_counts.most_common(5),
        "most_played_roles": role_counts.most_common(3),
    }


def analyze_matches(matches: List[dict], puuid: str) -> Tuple[List[dict], dict]:
    """
    Analyze all matches for a player.
    Returns (per-match stats, aggregated stats).
    """
    match_stats = []
    for match in matches:
        stats = extract_player_stats(match, puuid)
        if stats:
            match_stats.append(stats)
    
    aggregated = compute_aggregated_stats(match_stats)
    return match_stats, aggregated
