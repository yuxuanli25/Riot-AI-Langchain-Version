"""Pydantic schemas for structured outputs."""
from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field


class PlayerInfo(BaseModel):
    """Player identification info."""
    game_name: str
    tag_line: str
    puuid: str


class MatchStat(BaseModel):
    """Statistics for a single match."""
    match_id: str
    champion: str
    role: str
    win: bool
    kills: int
    deaths: int
    assists: int
    kda: float
    kill_participation: float
    cs: int
    cs_per_min: float
    gold_per_min: float
    damage_per_min: float
    vision_per_min: float
    damage_share: float
    game_duration_minutes: float


class SummaryStats(BaseModel):
    """Aggregated statistics over multiple matches."""
    total_matches: int
    wins: int
    losses: int
    winrate: float
    average_kda: float
    average_kp: float
    average_cs_per_min: float
    average_gold_per_min: float
    average_damage_per_min: float
    average_vision_per_min: float
    average_damage_share: float
    most_played_champions: List[tuple]
    most_played_roles: List[tuple]


class ChampionStats(BaseModel):
    """Statistics for a specific champion."""
    champion: str
    games: int
    wins: int
    losses: int
    winrate: float
    avg_kda: float
    avg_cs_per_min: float
    avg_damage_per_min: float
    avg_kill_participation: float
    roles: List[str]


class RoleStats(BaseModel):
    """Statistics for a specific role."""
    role: str
    games: int
    wins: int
    losses: int
    winrate: float
    avg_kda: float
    avg_cs_per_min: float
    avg_damage_per_min: float
    champions: List[str]


class SelectedMatches(BaseModel):
    """Selected representative matches."""
    best_games: List[Dict[str, Any]]
    worst_games: List[Dict[str, Any]]
    representative_games: List[Dict[str, Any]]


class AnalysisResult(BaseModel):
    """Complete analysis result."""
    player: PlayerInfo
    summary_stats: Dict[str, Any]
    match_stats: List[Dict[str, Any]]
    selected_matches: SelectedMatches
    role_breakdown: Dict[str, Any]
    champion_breakdown: Dict[str, Any]
    analysis: str


class AgentThought(BaseModel):
    """A single thought/action in agent reasoning."""
    type: str = Field(description="Type: thought, action, observation, or answer")
    content: str = Field(description="Content of the step")
    tool: Optional[str] = Field(default=None, description="Tool name if action")
    tool_input: Optional[Dict] = Field(default=None, description="Tool input if action")


class AgentResponse(BaseModel):
    """Complete agent response with reasoning trace."""
    session_id: str
    thoughts: List[AgentThought]
    final_answer: str
    player_info: Optional[PlayerInfo] = None
    stats: Optional[Dict[str, Any]] = None


# Request/Response models for API
class AnalyzeRequest(BaseModel):
    """Request for analysis endpoint."""
    game_name: str
    tag_line: str
    query: str = "Analyze this player's recent performance"


class FollowupRequest(BaseModel):
    """Request for followup endpoint."""
    session_id: str
    query: str


class StreamEvent(BaseModel):
    """Event for streaming response."""
    event: str = Field(description="Event type: thought, tool_call, tool_result, token, done")
    data: Dict[str, Any]
