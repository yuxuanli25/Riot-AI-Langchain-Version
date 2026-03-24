from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from .riot_api import fetch_player_matches, RiotAPIError
from .analysis import analyze_matches
from .rag import build_rag_context
from .llm import generate_summary

app = FastAPI(title="LoL Match Analyzer", version="1.0.0")

STATIC_DIR = Path(__file__).parent.parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    """Serve the frontend."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/analyze")
async def analyze_player(
    game_name: str = Query(..., description="Player's game name"),
    tag_line: str = Query(..., description="Player's tag line (e.g., NA1)")
):
    """
    Analyze a player's recent match history.
    
    1. Fetches Riot data
    2. Saves match JSON
    3. Computes statistics
    4. Runs RAG retrieval
    5. Generates LLM summary
    """
    try:
        puuid, matches = await fetch_player_matches(game_name, tag_line, count=20)
    except RiotAPIError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")
    
    if not matches:
        raise HTTPException(status_code=404, detail="No matches found for this player")
    
    match_stats, summary_stats = analyze_matches(matches, puuid)
    
    if not match_stats:
        raise HTTPException(status_code=404, detail="Could not extract player stats from matches")
    
    try:
        rag_context = build_rag_context(matches, puuid)
    except Exception as e:
        rag_context = "RAG context unavailable."
    
    try:
        llm_summary = await generate_summary(summary_stats, match_stats, rag_context)
    except Exception as e:
        llm_summary = f"LLM summary unavailable: {str(e)}"
    
    return {
        "player": {
            "game_name": game_name,
            "tag_line": tag_line,
            "puuid": puuid
        },
        "summary_stats": summary_stats,
        "match_stats": match_stats,
        "llm_summary": llm_summary
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}
