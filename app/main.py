"""FastAPI application for LoL Match Analyzer with LangChain Agent."""
import json
import asyncio
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional, AsyncIterator
from pathlib import Path

from .riot_api import fetch_player_matches, RiotAPIError
from .analysis import analyze_matches
from .rag import build_rag_context
from .llm import generate_summary

# Legacy agent (kept for backwards compatibility)
from .agent import agent as legacy_agent

# LangChain agent
from .lc_agent import run_analysis, run_followup
from .lc_memory import session_manager

app = FastAPI(
    title="LoL Match Analyzer",
    version="3.0.0",
    description="AI-powered League of Legends match analysis with LangChain agent"
)

STATIC_DIR = Path(__file__).parent.parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# Request/Response Models
class AnalyzeRequest(BaseModel):
    game_name: str
    tag_line: str
    query: Optional[str] = "Analyze this player's recent performance"


class FollowupRequest(BaseModel):
    session_id: str
    query: str


class LCAnalyzeRequest(BaseModel):
    """Request for LangChain agent analysis."""
    game_name: str
    tag_line: str
    query: str = "Analyze my recent performance and give me tips to improve"
    session_id: Optional[str] = None


class LCFollowupRequest(BaseModel):
    """Request for LangChain agent follow-up."""
    session_id: str
    query: str


# Static file routes
@app.get("/")
async def root():
    """Serve the frontend."""
    return FileResponse(str(STATIC_DIR / "index.html"))


# Health check
@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "version": "3.0.0"}


# ============================================================================
# Legacy Endpoints (kept for backwards compatibility)
# ============================================================================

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
    Legacy agent-powered analysis endpoint.
    
    Supports query-aware analysis with:
    - Automatic task routing
    - Representative match selection
    - Dynamic analysis dimensions
    - Session memory for follow-ups
    """
    try:
        result = await legacy_agent.run_initial_analysis(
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
    Legacy endpoint: Handle follow-up questions for an existing analysis session.
    
    Uses session memory to provide context-aware answers.
    """
    try:
        result = await legacy_agent.run_followup(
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


# ============================================================================
# LangChain Agent Endpoints (New)
# ============================================================================

@app.post("/lc/analyze")
async def lc_analyze(request: LCAnalyzeRequest):
    """
    LangChain agent analysis endpoint.
    
    Features:
    - OpenAI Functions agent with tool calling
    - Automatic tool selection based on query
    - Semantic search with reranking
    - Session memory for multi-turn conversations
    - Detailed execution trace
    """
    try:
        result = await run_analysis(
            game_name=request.game_name,
            tag_line=request.tag_line,
            query=request.query,
            session_id=request.session_id,
        )
        
        return {
            "session_id": result.get("session_id"),
            "output": result.get("output"),
            "trace": result.get("trace", []),
            "player_info": result.get("player_info"),
            "summary_stats": result.get("summary_stats"),
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LangChain agent error: {str(e)}")


@app.post("/lc/followup")
async def lc_followup(request: LCFollowupRequest):
    """
    LangChain agent follow-up endpoint.
    
    Continues conversation in an existing session with full context.
    """
    try:
        result = await run_followup(
            session_id=request.session_id,
            query=request.query,
        )
        
        if "error" in result:
            raise HTTPException(status_code=404, detail=result["error"])
        
        return {
            "session_id": result.get("session_id"),
            "output": result.get("output"),
            "trace": result.get("trace", []),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Followup error: {str(e)}")


@app.post("/lc/stream")
async def lc_stream(request: LCAnalyzeRequest):
    """
    LangChain agent streaming endpoint.
    
    Returns Server-Sent Events (SSE) for real-time updates:
    - thought: Agent reasoning
    - tool_start: Tool being called
    - tool_end: Tool result
    - token: LLM output token
    - done: Final result
    """
    async def event_generator() -> AsyncIterator[str]:
        try:
            result = await run_analysis(
                game_name=request.game_name,
                tag_line=request.tag_line,
                query=request.query,
                session_id=request.session_id,
            )
            
            events = result.get("events", [])
            
            # Stream events
            for event in events:
                yield f"data: {json.dumps(event)}\n\n"
                await asyncio.sleep(0.01)  # Small delay for streaming effect
            
            # Final result
            yield f"data: {json.dumps({'event': 'complete', 'data': {'session_id': result.get('session_id'), 'output': result.get('output')}})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'event': 'error', 'data': {'message': str(e)}})}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


# ============================================================================
# Session Management Endpoints
# ============================================================================

@app.get("/sessions")
async def list_sessions():
    """List all active sessions."""
    sessions = session_manager.get_all_sessions()
    summaries = []
    for sid in sessions:
        summary = session_manager.get_session_summary(sid)
        if summary:
            summaries.append(summary)
    return {"sessions": summaries}


@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Get details for a specific session."""
    summary = session_manager.get_session_summary(session_id)
    if not summary:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    
    history = session_manager.get_chat_history(session_id)
    return {
        **summary,
        "chat_history": history,
    }


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session."""
    if not session_manager.session_exists(session_id):
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    
    session_manager.clear_session(session_id)
    return {"status": "deleted", "session_id": session_id}
