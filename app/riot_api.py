import os
import json
import httpx
from pathlib import Path
from typing import Optional, Tuple, List
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from dotenv import load_dotenv

load_dotenv()

RIOT_API_KEY = os.getenv("RIOT_API_KEY")
AMERICAS_BASE_URL = "https://americas.api.riotgames.com"
NA1_BASE_URL = "https://na1.api.riotgames.com"
DATA_DIR = Path(__file__).parent.parent / "data" / "matches"


class RiotAPIError(Exception):
    """Custom exception for Riot API errors with helpful messages."""
    pass


def get_headers():
    return {"X-Riot-Token": RIOT_API_KEY}


def handle_riot_error(response: httpx.Response, context: str = ""):
    """Convert HTTP errors to helpful messages."""
    status = response.status_code
    if status == 401:
        raise RiotAPIError("Invalid or expired Riot API key. Please check your RIOT_API_KEY in .env file.")
    elif status == 403:
        raise RiotAPIError("Access forbidden. Your API key may not have permission for this endpoint.")
    elif status == 404:
        raise RiotAPIError(f"Not found: {context}. Please check the game name and tag line are correct.")
    elif status == 429:
        raise RiotAPIError("Rate limit exceeded. Please wait a moment and try again.")
    else:
        raise RiotAPIError(f"Riot API error ({status}): {response.text}")


async def get_puuid(game_name: str, tag_line: str) -> str:
    """Get player's PUUID from Riot ID (gameName#tagLine)."""
    if not RIOT_API_KEY or RIOT_API_KEY == "your_riot_api_key_here":
        raise RiotAPIError("Riot API key not configured. Please add your key to the .env file.")
    
    url = f"{AMERICAS_BASE_URL}/riot/account/v1/accounts/by-riot-id/{game_name}/{tag_line}"
    async with httpx.AsyncClient() as client:
        response = await client.get(url, headers=get_headers(), timeout=30.0)
        if response.status_code != 200:
            handle_riot_error(response, f"Player '{game_name}#{tag_line}'")
        data = response.json()
        return data["puuid"]


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), retry=retry_if_exception_type(httpx.TimeoutException))
async def get_match_ids(puuid: str, count: int = 20) -> List[str]:
    """Fetch the last N match IDs for a player."""
    url = f"{AMERICAS_BASE_URL}/lol/match/v5/matches/by-puuid/{puuid}/ids"
    params = {"start": 0, "count": count}
    async with httpx.AsyncClient() as client:
        response = await client.get(url, headers=get_headers(), params=params, timeout=30.0)
        if response.status_code != 200:
            handle_riot_error(response, "Match history")
        return response.json()


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), retry=retry_if_exception_type(httpx.TimeoutException))
async def get_match_detail(match_id: str) -> dict:
    """Fetch detailed match data for a specific match."""
    url = f"{AMERICAS_BASE_URL}/lol/match/v5/matches/{match_id}"
    async with httpx.AsyncClient() as client:
        response = await client.get(url, headers=get_headers(), timeout=30.0)
        if response.status_code != 200:
            handle_riot_error(response, f"Match {match_id}")
        return response.json()


def save_match_to_file(match_id: str, match_data: dict) -> Path:
    """Save match JSON to local file."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    file_path = DATA_DIR / f"match_{match_id}.json"
    with open(file_path, "w") as f:
        json.dump(match_data, f, indent=2)
    return file_path


def load_match_from_file(match_id: str) -> Optional[dict]:
    """Load match JSON from local file if exists."""
    file_path = DATA_DIR / f"match_{match_id}.json"
    if file_path.exists():
        with open(file_path, "r") as f:
            return json.load(f)
    return None


async def fetch_player_matches(game_name: str, tag_line: str, count: int = 20) -> Tuple[str, List[dict]]:
    """
    Fetch a player's recent matches.
    Returns (puuid, list of match details).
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
    
    return puuid, matches
