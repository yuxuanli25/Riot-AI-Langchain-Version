"""Tools for generating LLM summaries."""
from typing import List, Dict, Optional
from ..llm import call_llm
from .retrieval_tools import build_context_from_stats, format_match_evidence


async def generate_general_summary(
    summary_stats: dict,
    match_stats: List[dict],
    selected_matches: Dict,
    role_breakdown: Dict = None,
    champion_breakdown: Dict = None,
    rag_context: str = "",
) -> str:
    """Generate a general performance summary."""
    context = build_context_from_stats(
        summary_stats, match_stats, selected_matches,
        role_breakdown, champion_breakdown
    )
    
    if rag_context:
        context += f"\n\n## Additional Context\n{rag_context}"
    
    system = """You are an expert League of Legends analyst. Provide a comprehensive performance summary.
Include: Overall assessment, key strengths, areas to improve, champion/role trends, and specific recommendations.
Be concise but data-driven. Reference actual numbers."""

    user = f"""Analyze this player's recent performance:

{context}

Provide a complete performance summary."""

    return await call_llm(system, user)


async def generate_weakness_summary(
    summary_stats: dict,
    match_stats: List[dict],
    selected_matches: Dict,
    role_breakdown: Dict = None,
    champion_breakdown: Dict = None,
) -> str:
    """Generate a weakness-focused analysis."""
    context = build_context_from_stats(
        summary_stats, match_stats, selected_matches,
        role_breakdown, champion_breakdown
    )
    
    system = """You are an expert League of Legends coach. Focus on identifying weaknesses and areas for improvement.
Be specific, actionable, and reference actual data from the matches."""

    user = f"""Analyze this player's weaknesses:

{context}

Focus on:
1. Consistent problem areas (deaths, CS, vision, etc.)
2. Specific situations where they struggle
3. Champions or roles they perform poorly on
4. Concrete improvement suggestions"""

    return await call_llm(system, user)


async def generate_strength_summary(
    summary_stats: dict,
    match_stats: List[dict],
    selected_matches: Dict,
    role_breakdown: Dict = None,
    champion_breakdown: Dict = None,
) -> str:
    """Generate a strength-focused analysis."""
    context = build_context_from_stats(
        summary_stats, match_stats, selected_matches,
        role_breakdown, champion_breakdown
    )
    
    system = """You are an expert League of Legends analyst. Focus on identifying strengths and what the player does well.
Highlight their best performances and patterns of success."""

    user = f"""Analyze this player's strengths:

{context}

Focus on:
1. What they consistently do well
2. Their best champions and roles
3. Standout performances
4. How they can leverage these strengths"""

    return await call_llm(system, user)


async def generate_role_specific_summary(
    summary_stats: dict,
    match_stats: List[dict],
    selected_matches: Dict,
    role: str,
    role_breakdown: Dict,
) -> str:
    """Generate analysis specific to a role."""
    role_upper = role.upper()
    role_stats = role_breakdown.get(role_upper, {})
    
    role_matches = [m for m in match_stats if m.get("role", "").upper() == role_upper]
    
    context = f"""## {role_upper} Performance

Games Played: {role_stats.get('games', 0)}
Win Rate: {role_stats.get('winrate', 0)}%
Average KDA: {role_stats.get('avg_kda', 0)}
Average CS/min: {role_stats.get('avg_cs_per_min', 0)}
Average Damage/min: {role_stats.get('avg_damage_per_min', 0)}
Champions Played: {', '.join(role_stats.get('champions', []))}

## Recent {role_upper} Games
"""
    for m in role_matches[:5]:
        context += f"\n{format_match_evidence(m, role_upper)}"
    
    system = f"""You are an expert League of Legends {role} coach. Analyze this player's {role} performance specifically."""

    user = f"""{context}

Provide {role}-specific analysis:
1. How well do they play the {role} position?
2. Champion pool assessment for {role}
3. {role}-specific metrics evaluation
4. Recommendations for improving as {role}"""

    return await call_llm(system, user)


async def generate_champion_specific_summary(
    summary_stats: dict,
    match_stats: List[dict],
    selected_matches: Dict,
    champion: str,
    champion_breakdown: Dict,
) -> str:
    """Generate analysis specific to a champion."""
    champ_stats = champion_breakdown.get(champion, {})
    
    champ_matches = [m for m in match_stats if m.get("champion", "").lower() == champion.lower()]
    
    context = f"""## {champion} Performance

Games Played: {champ_stats.get('games', 0)}
Win Rate: {champ_stats.get('winrate', 0)}%
Average KDA: {champ_stats.get('avg_kda', 0)}
Average CS/min: {champ_stats.get('avg_cs_per_min', 0)}
Average Damage/min: {champ_stats.get('avg_damage_per_min', 0)}
Average Kill Participation: {champ_stats.get('avg_kill_participation', 0)}%
Roles Played: {', '.join(champ_stats.get('roles', []))}

## Recent {champion} Games
"""
    for m in champ_matches[:5]:
        context += f"\n{format_match_evidence(m, champion)}"
    
    system = f"""You are an expert League of Legends analyst specializing in {champion}. Analyze this player's {champion} performance."""

    user = f"""{context}

Provide {champion}-specific analysis:
1. Overall {champion} proficiency
2. Comparison to typical {champion} benchmarks
3. Specific strengths and weaknesses on {champion}
4. Tips to improve {champion} gameplay"""

    return await call_llm(system, user)


async def generate_trend_summary(
    summary_stats: dict,
    match_stats: List[dict],
    selected_matches: Dict,
) -> str:
    """Generate trend analysis over recent games."""
    first_half = match_stats[len(match_stats)//2:]
    second_half = match_stats[:len(match_stats)//2]
    
    def compute_avg(matches, key):
        if not matches:
            return 0
        return sum(m[key] for m in matches) / len(matches)
    
    context = f"""## Trend Analysis

### Earlier Games (Older)
- Games: {len(first_half)}
- Win Rate: {round(sum(1 for m in first_half if m['win']) / max(len(first_half), 1) * 100, 1)}%
- Average KDA: {round(compute_avg(first_half, 'kda'), 2)}
- Average CS/min: {round(compute_avg(first_half, 'cs_per_min'), 1)}

### Recent Games (Newer)
- Games: {len(second_half)}
- Win Rate: {round(sum(1 for m in second_half if m['win']) / max(len(second_half), 1) * 100, 1)}%
- Average KDA: {round(compute_avg(second_half, 'kda'), 2)}
- Average CS/min: {round(compute_avg(second_half, 'cs_per_min'), 1)}
"""

    system = """You are an expert League of Legends analyst. Analyze performance trends over time."""

    user = f"""{context}

Analyze:
1. Is the player improving or declining?
2. What metrics show the most change?
3. Potential reasons for the trend
4. Suggestions based on the trend"""

    return await call_llm(system, user)


async def generate_best_worst_summary(
    selected_matches: Dict,
) -> str:
    """Generate analysis of best and worst games."""
    best = selected_matches.get("best_games", [])
    worst = selected_matches.get("worst_games", [])
    
    context = "## Best Games\n"
    for g in best:
        context += f"{format_match_evidence(g, 'Best')}\n"
    
    context += "\n## Worst Games\n"
    for g in worst:
        context += f"{format_match_evidence(g, 'Worst')}\n"
    
    system = """You are an expert League of Legends analyst. Compare best and worst performances to identify patterns."""

    user = f"""{context}

Analyze:
1. What made the best games successful?
2. What went wrong in the worst games?
3. Key differences between success and failure
4. Lessons to apply from this comparison"""

    return await call_llm(system, user)


async def generate_followup_answer(
    query: str,
    session_data: Dict,
    supporting_evidence: List[str],
    previous_answer: str = "",
) -> str:
    """Generate answer for a follow-up question."""
    context = f"""## Previous Analysis
{previous_answer[:500] if previous_answer else 'No previous analysis'}

## Supporting Evidence
"""
    for ev in supporting_evidence:
        context += f"- {ev}\n"
    
    context += f"""
## Session Stats
- Total Games: {session_data.get('summary_stats', {}).get('total_matches', 0)}
- Win Rate: {session_data.get('summary_stats', {}).get('winrate', 0)}%
- Average KDA: {session_data.get('summary_stats', {}).get('average_kda', 0)}
"""

    system = """You are an expert League of Legends analyst answering a follow-up question.
Use the provided context and evidence to give a specific, helpful answer."""

    user = f"""{context}

Follow-up Question: {query}

Provide a focused answer based on the evidence."""

    return await call_llm(system, user)
