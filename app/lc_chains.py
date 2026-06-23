"""LangChain chains for structured analysis workflows."""
import json
from typing import Dict, Any, Optional

from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain.chains import LLMChain, SequentialChain

from .langchain_config import get_chat_model
from .lc_prompts import (
    general_analysis_prompt,
    weakness_analysis_prompt,
    strength_analysis_prompt,
    champion_analysis_prompt,
    role_analysis_prompt,
    followup_prompt,
    comparison_prompt,
    quick_summary_prompt,
)


def _format_stats(stats: Dict) -> str:
    """Format statistics dictionary for prompt."""
    if not stats:
        return "No statistics available"
    
    lines = []
    for key, value in stats.items():
        formatted_key = key.replace("_", " ").title()
        if isinstance(value, float):
            lines.append(f"- {formatted_key}: {value:.2f}")
        elif isinstance(value, list):
            lines.append(f"- {formatted_key}: {', '.join(str(v) for v in value[:5])}")
        else:
            lines.append(f"- {formatted_key}: {value}")
    return "\n".join(lines)


def _format_games(games: list) -> str:
    """Format games list for prompt."""
    if not games:
        return "No games available"
    
    lines = []
    for g in games[:5]:
        result = "Win" if g.get("win") else "Loss"
        lines.append(
            f"- {g.get('champion', 'Unknown')} ({g.get('role', 'Unknown')}): "
            f"{result}, KDA: {g.get('kda', 0):.2f}, "
            f"CS/min: {g.get('cs_per_min', 0):.1f}"
        )
    return "\n".join(lines)


class AnalysisChains:
    """Collection of analysis chains."""
    
    def __init__(self, streaming: bool = False):
        self.llm = get_chat_model(streaming=streaming)
        self.parser = StrOutputParser()
    
    def get_general_analysis_chain(self):
        """Chain for general performance analysis."""
        return (
            {
                "player_name": RunnablePassthrough(),
                "summary_stats": RunnableLambda(lambda x: _format_stats(x.get("summary_stats", {}))),
                "match_context": RunnableLambda(lambda x: x.get("match_context", "")),
            }
            | general_analysis_prompt
            | self.llm
            | self.parser
        )
    
    def get_weakness_chain(self):
        """Chain for weakness analysis."""
        return (
            {
                "player_name": RunnableLambda(lambda x: x.get("player_name", "Unknown")),
                "summary_stats": RunnableLambda(lambda x: _format_stats(x.get("summary_stats", {}))),
                "worst_games": RunnableLambda(lambda x: _format_games(x.get("worst_games", []))),
                "weakness_data": RunnableLambda(lambda x: json.dumps(x.get("weakness_data", {}), indent=2)),
                "match_context": RunnableLambda(lambda x: x.get("match_context", "")),
            }
            | weakness_analysis_prompt
            | self.llm
            | self.parser
        )
    
    def get_strength_chain(self):
        """Chain for strength analysis."""
        return (
            {
                "player_name": RunnableLambda(lambda x: x.get("player_name", "Unknown")),
                "summary_stats": RunnableLambda(lambda x: _format_stats(x.get("summary_stats", {}))),
                "best_games": RunnableLambda(lambda x: _format_games(x.get("best_games", []))),
                "strength_data": RunnableLambda(lambda x: json.dumps(x.get("strength_data", {}), indent=2)),
                "match_context": RunnableLambda(lambda x: x.get("match_context", "")),
            }
            | strength_analysis_prompt
            | self.llm
            | self.parser
        )
    
    def get_champion_chain(self):
        """Chain for champion-specific analysis."""
        return (
            {
                "player_name": RunnableLambda(lambda x: x.get("player_name", "Unknown")),
                "champion": RunnableLambda(lambda x: x.get("champion", "Unknown")),
                "champion_stats": RunnableLambda(lambda x: _format_stats(x.get("champion_stats", {}))),
                "recent_games": RunnableLambda(lambda x: _format_games(x.get("recent_games", []))),
                "match_context": RunnableLambda(lambda x: x.get("match_context", "")),
            }
            | champion_analysis_prompt
            | self.llm
            | self.parser
        )
    
    def get_role_chain(self):
        """Chain for role-specific analysis."""
        return (
            {
                "player_name": RunnableLambda(lambda x: x.get("player_name", "Unknown")),
                "role": RunnableLambda(lambda x: x.get("role", "Unknown")),
                "role_stats": RunnableLambda(lambda x: _format_stats(x.get("role_stats", {}))),
                "champions_in_role": RunnableLambda(lambda x: ", ".join(x.get("champions_in_role", []))),
                "match_context": RunnableLambda(lambda x: x.get("match_context", "")),
            }
            | role_analysis_prompt
            | self.llm
            | self.parser
        )
    
    def get_comparison_chain(self):
        """Chain for comparing two subjects."""
        return (
            {
                "player_name": RunnableLambda(lambda x: x.get("player_name", "Unknown")),
                "subject1": RunnableLambda(lambda x: x.get("subject1", "")),
                "subject2": RunnableLambda(lambda x: x.get("subject2", "")),
                "data1": RunnableLambda(lambda x: _format_stats(x.get("data1", {}))),
                "data2": RunnableLambda(lambda x: _format_stats(x.get("data2", {}))),
                "context": RunnableLambda(lambda x: x.get("context", "")),
            }
            | comparison_prompt
            | self.llm
            | self.parser
        )
    
    def get_quick_summary_chain(self):
        """Chain for quick summaries (good for streaming)."""
        return (
            {
                "player_name": RunnableLambda(lambda x: x.get("player_name", "Unknown")),
                "summary_stats": RunnableLambda(lambda x: _format_stats(x.get("summary_stats", {}))),
            }
            | quick_summary_prompt
            | self.llm
            | self.parser
        )


async def run_general_analysis(
    player_name: str,
    summary_stats: Dict,
    match_context: str,
) -> str:
    """Run general analysis chain."""
    chains = AnalysisChains()
    chain = chains.get_general_analysis_chain()
    
    result = await chain.ainvoke({
        "player_name": player_name,
        "summary_stats": summary_stats,
        "match_context": match_context,
    })
    return result


async def run_weakness_analysis(
    player_name: str,
    summary_stats: Dict,
    worst_games: list,
    weakness_data: Dict,
    match_context: str,
) -> str:
    """Run weakness analysis chain."""
    chains = AnalysisChains()
    chain = chains.get_weakness_chain()
    
    result = await chain.ainvoke({
        "player_name": player_name,
        "summary_stats": summary_stats,
        "worst_games": worst_games,
        "weakness_data": weakness_data,
        "match_context": match_context,
    })
    return result


async def run_strength_analysis(
    player_name: str,
    summary_stats: Dict,
    best_games: list,
    strength_data: Dict,
    match_context: str,
) -> str:
    """Run strength analysis chain."""
    chains = AnalysisChains()
    chain = chains.get_strength_chain()
    
    result = await chain.ainvoke({
        "player_name": player_name,
        "summary_stats": summary_stats,
        "best_games": best_games,
        "strength_data": strength_data,
        "match_context": match_context,
    })
    return result


async def run_champion_analysis(
    player_name: str,
    champion: str,
    champion_stats: Dict,
    recent_games: list,
    match_context: str,
) -> str:
    """Run champion-specific analysis chain."""
    chains = AnalysisChains()
    chain = chains.get_champion_chain()
    
    result = await chain.ainvoke({
        "player_name": player_name,
        "champion": champion,
        "champion_stats": champion_stats,
        "recent_games": recent_games,
        "match_context": match_context,
    })
    return result
