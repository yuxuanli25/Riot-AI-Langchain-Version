"""Tool-calling AI agent for League of Legends match analysis."""
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

from .router import route_query, RouteResult
from .memory import create_session, get_session, update_session, Session
from .tools import (
    fetch_recent_matches,
    compute_match_stats,
    compute_summary_stats,
    select_best_games,
    select_worst_games,
    select_representative_games,
    get_role_breakdown,
    get_champion_breakdown,
    retrieve_match_context,
    retrieve_supporting_evidence,
    generate_general_summary,
    generate_weakness_summary,
    generate_strength_summary,
    generate_role_specific_summary,
    generate_champion_specific_summary,
    generate_followup_answer,
    generate_trend_summary,
    generate_best_worst_summary,
)


@dataclass
class AgentTrace:
    """Trace of agent execution steps."""
    steps: List[str] = field(default_factory=list)
    
    def add(self, step: str):
        self.steps.append(step)
    
    def to_list(self) -> List[str]:
        return self.steps


@dataclass
class AnalysisResult:
    """Result of initial analysis."""
    session_id: str
    player: Dict
    task_type: str
    summary_stats: Dict
    match_stats: List[Dict]
    selected_matches: Dict
    role_breakdown: Dict
    champion_breakdown: Dict
    llm_summary: str
    agent_trace: List[str]


@dataclass
class FollowupResult:
    """Result of follow-up query."""
    session_id: str
    task_type: str
    answer: str
    agent_trace: List[str]


class AnalysisAgent:
    """
    Tool-calling agent for League of Legends match analysis.
    
    Supports:
    - Query-aware analysis
    - Automatic representative match selection
    - Dynamic analysis dimensions
    - Multi-turn follow-up Q&A
    """
    
    async def run_initial_analysis(
        self,
        game_name: str,
        tag_line: str,
        user_query: str,
    ) -> AnalysisResult:
        """
        Run initial analysis for a player.
        
        Flow:
        1. Route the query
        2. Fetch matches
        3. Compute stats
        4. Select representative games
        5. Build context
        6. Generate summary
        7. Save session
        """
        trace = AgentTrace()
        
        route_result = route_query(user_query, has_session=False)
        trace.add(f"Routed query to: {route_result.task_type}")
        if route_result.champion:
            trace.add(f"Detected champion: {route_result.champion}")
        if route_result.role:
            trace.add(f"Detected role: {route_result.role}")
        
        player_info, raw_matches = await fetch_recent_matches(game_name, tag_line, count=20)
        trace.add(f"Fetched {len(raw_matches)} matches")
        
        if not raw_matches:
            return AnalysisResult(
                session_id="",
                player=player_info,
                task_type=route_result.task_type,
                summary_stats={},
                match_stats=[],
                selected_matches={},
                role_breakdown={},
                champion_breakdown={},
                llm_summary="No matches found for this player.",
                agent_trace=trace.to_list()
            )
        
        match_stats = compute_match_stats(raw_matches, player_info["puuid"])
        trace.add(f"Computed stats for {len(match_stats)} matches")
        
        summary_stats = compute_summary_stats(match_stats)
        trace.add("Computed summary statistics")
        
        role_breakdown = get_role_breakdown(match_stats)
        trace.add(f"Computed role breakdown: {list(role_breakdown.keys())}")
        
        champion_breakdown = get_champion_breakdown(match_stats)
        trace.add(f"Computed champion breakdown: {len(champion_breakdown)} champions")
        
        best_games = select_best_games(match_stats, top_k=2)
        trace.add(f"Selected {len(best_games)} best games")
        
        worst_games = select_worst_games(match_stats, top_k=2)
        trace.add(f"Selected {len(worst_games)} worst games")
        
        rep_games = select_representative_games(match_stats, top_k=2)
        trace.add(f"Selected {len(rep_games)} representative games")
        
        selected_matches = {
            "best_games": best_games,
            "worst_games": worst_games,
            "representative_games": rep_games,
        }
        
        rag_context = ""
        try:
            # Use semantic chunking + reranking with optional filters
            rag_docs = retrieve_match_context(
                query=user_query, 
                matches=raw_matches, 
                puuid=player_info["puuid"], 
                top_k=5,
                use_rerank=True,
                filter_champion=route_result.champion,
                filter_role=route_result.role,
            )
            rag_context = "\n\n".join(rag_docs)
            trace.add(f"Retrieved {len(rag_docs)} context chunks (semantic + rerank)")
            if route_result.champion:
                trace.add(f"Filtered by champion: {route_result.champion}")
            if route_result.role:
                trace.add(f"Filtered by role: {route_result.role}")
        except Exception as e:
            trace.add(f"RAG retrieval failed: {str(e)}")
        
        llm_summary = await self._generate_summary(
            route_result=route_result,
            summary_stats=summary_stats,
            match_stats=match_stats,
            selected_matches=selected_matches,
            role_breakdown=role_breakdown,
            champion_breakdown=champion_breakdown,
            rag_context=rag_context,
            trace=trace,
        )
        
        session = create_session(
            player_info=player_info,
            match_stats=match_stats,
            summary_stats=summary_stats,
            selected_matches=selected_matches,
            role_breakdown=role_breakdown,
            champion_breakdown=champion_breakdown,
            raw_matches=raw_matches,
        )
        
        update_session(session.session_id, {
            "previous_query": user_query,
            "previous_answer": llm_summary,
            "previous_task_type": route_result.task_type,
        })
        
        trace.add(f"Created session: {session.session_id}")
        
        return AnalysisResult(
            session_id=session.session_id,
            player=player_info,
            task_type=route_result.task_type,
            summary_stats=summary_stats,
            match_stats=match_stats,
            selected_matches=selected_matches,
            role_breakdown=role_breakdown,
            champion_breakdown=champion_breakdown,
            llm_summary=llm_summary,
            agent_trace=trace.to_list()
        )
    
    async def run_followup(
        self,
        session_id: str,
        user_query: str,
    ) -> FollowupResult:
        """
        Handle a follow-up query for an existing session.
        
        Flow:
        1. Load session
        2. Route query
        3. Retrieve supporting evidence
        4. Generate answer
        """
        trace = AgentTrace()
        
        session = get_session(session_id)
        if not session:
            return FollowupResult(
                session_id=session_id,
                task_type="error",
                answer="Session not found. Please start a new analysis.",
                agent_trace=["Session not found"]
            )
        
        trace.add(f"Loaded session: {session_id}")
        
        route_result = route_query(user_query, has_session=True)
        trace.add(f"Routed follow-up to: {route_result.task_type}")
        
        session_data = session.to_dict()
        
        if route_result.task_type == "follow_up_qa":
            evidence = retrieve_supporting_evidence(user_query, session_data, top_k=3)
            trace.add(f"Retrieved {len(evidence)} supporting evidence pieces")
            
            answer = await generate_followup_answer(
                query=user_query,
                session_data=session_data,
                supporting_evidence=evidence,
                previous_answer=session.previous_answer,
            )
            trace.add("Generated follow-up answer")
            
        else:
            answer = await self._generate_summary(
                route_result=route_result,
                summary_stats=session.summary_stats,
                match_stats=session.match_stats,
                selected_matches=session.selected_matches,
                role_breakdown=session.role_breakdown,
                champion_breakdown=session.champion_breakdown,
                rag_context="",
                trace=trace,
            )
        
        update_session(session_id, {
            "previous_query": user_query,
            "previous_answer": answer,
            "previous_task_type": route_result.task_type,
        })
        
        return FollowupResult(
            session_id=session_id,
            task_type=route_result.task_type,
            answer=answer,
            agent_trace=trace.to_list()
        )
    
    async def _generate_summary(
        self,
        route_result: RouteResult,
        summary_stats: Dict,
        match_stats: List[Dict],
        selected_matches: Dict,
        role_breakdown: Dict,
        champion_breakdown: Dict,
        rag_context: str,
        trace: AgentTrace,
    ) -> str:
        """Generate the appropriate summary based on task type."""
        task = route_result.task_type
        
        try:
            if task == "weakness_analysis":
                trace.add("Generating weakness analysis")
                return await generate_weakness_summary(
                    summary_stats, match_stats, selected_matches,
                    role_breakdown, champion_breakdown
                )
            
            elif task == "strength_analysis":
                trace.add("Generating strength analysis")
                return await generate_strength_summary(
                    summary_stats, match_stats, selected_matches,
                    role_breakdown, champion_breakdown
                )
            
            elif task == "role_specific_analysis" and route_result.role:
                trace.add(f"Generating {route_result.role} role analysis")
                return await generate_role_specific_summary(
                    summary_stats, match_stats, selected_matches,
                    route_result.role, role_breakdown
                )
            
            elif task == "champion_specific_analysis" and route_result.champion:
                trace.add(f"Generating {route_result.champion} champion analysis")
                return await generate_champion_specific_summary(
                    summary_stats, match_stats, selected_matches,
                    route_result.champion, champion_breakdown
                )
            
            elif task == "trend_comparison":
                trace.add("Generating trend comparison")
                return await generate_trend_summary(
                    summary_stats, match_stats, selected_matches
                )
            
            elif task == "best_worst_games":
                trace.add("Generating best/worst games analysis")
                return await generate_best_worst_summary(selected_matches)
            
            else:
                trace.add("Generating general summary")
                return await generate_general_summary(
                    summary_stats, match_stats, selected_matches,
                    role_breakdown, champion_breakdown, rag_context
                )
                
        except Exception as e:
            trace.add(f"LLM generation failed: {str(e)}")
            return f"Summary generation failed: {str(e)}"


agent = AnalysisAgent()
