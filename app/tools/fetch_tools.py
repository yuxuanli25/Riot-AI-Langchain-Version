"""Tools for fetching data from Riot API."""
from typing import Dict, List, Tuple
from ..riot_api import (
    get_puuid,
    get_match_ids,
    get_match_detail,
    save_match_to_file,
    load_match_from_file,
    RiotAPIError,
)


async def get_player_identity(game_name: str, tag_line: str) -> Dict:
    """
    Get player identity information from Riot ID.
    
    Returns:
        dict with game_name, tag_line, puuid
    """
    puuid = await get_puuid(game_name, tag_line)
    return {
        "game_name": game_name,
        "tag_line": tag_line,
        "puuid": puuid,
    }


async def fetch_recent_matches(
    game_name: str, 
    tag_line: str, 
    count: int = 20
) -> Tuple[Dict, List[dict]]:
    """
    Fetch a player's recent matches.
    
    Returns:
        (player_info, list of match details)
    """
    puuid = await get_puuid(game_name, tag_line)
    match_ids = await get_match_ids(puuid, count)
    
    matches = []
    for match_id in match_ids:
        cached = load_match_from_file(match_id)
        if cached:
            matches.append(cached)
        else:
            match_data = await get_match_detail(match_id)
            save_match_to_file(match_id, match_data)
            matches.append(match_data)
    
    player_info = {
        "game_name": game_name,
        "tag_line": tag_line,
        "puuid": puuid,
    }
    
    return player_info, matches
