"""LangChain tools for fetching data from Riot API."""
import json
import asyncio
from typing import Optional
from langchain.tools import tool
from langchain_core.tools import ToolException

from ..riot_api import (
    get_puuid,
    get_match_ids,
    get_match_detail,
    save_match_to_file,
    load_match_from_file,
    RiotAPIError,
)


def _run_async(coro):
    """Run async coroutine in sync context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, coro)
                return future.result()
        else:
            return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


@tool
def get_player_info(game_name: str, tag_line: str) -> str:
    """
    Get player identity information from Riot ID.
    
    Args:
        game_name: Player's game name (e.g., "Faker")
        tag_line: Player's tag line (e.g., "KR1")
    
    Returns:
        JSON string with player info including puuid
    """
    async def _fetch():
        puuid = await get_puuid(game_name, tag_line)
        return json.dumps({
            "game_name": game_name,
            "tag_line": tag_line,
            "puuid": puuid,
            "status": "success"
        })
    
    try:
        return _run_async(_fetch())
    except RiotAPIError as e:
        raise ToolException(f"Failed to get player info: {str(e)}")
    except Exception as e:
        raise ToolException(f"Error: {str(e)}")


@tool
def fetch_player_matches(game_name: str, tag_line: str, count: int = 20) -> str:
    """
    Fetch a player's recent match history from Riot API.
    
    Args:
        game_name: Player's game name
        tag_line: Player's tag line
        count: Number of matches to fetch (default 20, max 100)
    
    Returns:
        JSON string with player info and match count
    """
    async def _fetch():
        puuid = await get_puuid(game_name, tag_line)
        match_ids = await get_match_ids(puuid, min(count, 100))
        
        matches = []
        for match_id in match_ids:
            cached = load_match_from_file(match_id)
            if cached:
                matches.append(cached)
            else:
                match_data = await get_match_detail(match_id)
                save_match_to_file(match_id, match_data)
                matches.append(match_data)
        
        return json.dumps({
            "status": "success",
            "player": {
                "game_name": game_name,
                "tag_line": tag_line,
                "puuid": puuid,
            },
            "match_count": len(matches),
            "match_ids": [m.get("metadata", {}).get("matchId", "") for m in matches],
        })
    
    try:
        return _run_async(_fetch())
    except RiotAPIError as e:
        raise ToolException(f"Failed to fetch matches: {str(e)}")
    except Exception as e:
        raise ToolException(f"Error: {str(e)}")


@tool
def get_match_details(match_id: str) -> str:
    """
    Get detailed information for a specific match.
    
    Args:
        match_id: The match ID (e.g., "NA1_1234567890")
    
    Returns:
        JSON string with match details
    """
    async def _fetch():
        cached = load_match_from_file(match_id)
        if cached:
            match_data = cached
        else:
            match_data = await get_match_detail(match_id)
            save_match_to_file(match_id, match_data)
        
        info = match_data.get("info", {})
        return json.dumps({
            "match_id": match_id,
            "game_duration": info.get("gameDuration", 0) / 60,
            "game_mode": info.get("gameMode", ""),
            "participant_count": len(info.get("participants", [])),
        })
    
    try:
        return _run_async(_fetch())
    except RiotAPIError as e:
        raise ToolException(f"Failed to get match details: {str(e)}")
    except Exception as e:
        raise ToolException(f"Error: {str(e)}")
