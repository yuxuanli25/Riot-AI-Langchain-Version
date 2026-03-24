from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
from pathlib import Path

from .riot_api import fetch_player_matches, RiotAPIError
from .analysis import analyze_matches
from .rag import build_rag_context
from .llm import generate_summary
from .agent import agent

app = FastAPI(title="LoL Match Analyzer", version="2.0.0")

STATIC_DIR = Path(__file__).parent.parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AnalyzeRequest(BaseModel):
    game_name: str
    tag_line: str
    query: Optional[str] = "Analyze this player's recent performance"


class FollowupRequest(BaseModel):
    session_id: str
    query: str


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
    Legacy endpoint: Analyze a player's recent match history.
    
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


@app.post("/agent/analyze")
async def agent_analyze(request: AnalyzeRequest):
    """
    Agent-powered analysis endpoint.
    
    Supports query-aware analysis with:
    - Automatic task routing
    - Representative match selection
    - Dynamic analysis dimensions
    - Session memory for follow-ups
    """
    try:
        result = await agent.run_initial_analysis(
            game_name=request.game_name,
            tag_line=request.tag_line,
            user_query=request.query,
        )
    except RiotAPIError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")
    
    return {
        "session_id": result.session_id,
        "player": result.player,
        "task_type": result.task_type,
        "summary_stats": result.summary_stats,
        "match_stats": result.match_stats,
        "selected_matches": result.selected_matches,
        "role_breakdown": result.role_breakdown,
        "champion_breakdown": result.champion_breakdown,
        "agent_trace": result.agent_trace,
        "llm_summary": result.llm_summary,
    }


@app.post("/agent/followup")
async def agent_followup(request: FollowupRequest):
    """
    Handle follow-up questions for an existing analysis session.
    
    Uses session memory to provide context-aware answers.
    """
    try:
        result = await agent.run_followup(
            session_id=request.session_id,
            user_query=request.query,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Followup error: {str(e)}")
    
    return {
        "session_id": result.session_id,
        "task_type": result.task_type,
        "agent_trace": result.agent_trace,
        "answer": result.answer,
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}
