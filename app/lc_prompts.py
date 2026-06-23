"""LangChain prompt templates for LoL analysis."""
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate


# General analysis prompt
GENERAL_ANALYSIS_TEMPLATE = """You are an expert League of Legends analyst reviewing a player's recent performance.

Player: {player_name}
Region: NA

## Statistics Summary
{summary_stats}

## Match Context
{match_context}

Based on this data, provide a comprehensive analysis covering:
1. **Overall Performance**: Win rate, consistency, and general trends
2. **Strengths**: What this player does well (with specific data)
3. **Weaknesses**: Areas that need improvement (with specific data)
4. **Champion Pool**: Analysis of their champion choices and performance
5. **Recommendations**: 2-3 specific, actionable tips for improvement

Be specific and reference actual numbers from the data. Be encouraging but honest."""

general_analysis_prompt = ChatPromptTemplate.from_template(GENERAL_ANALYSIS_TEMPLATE)


# Weakness analysis prompt
WEAKNESS_ANALYSIS_TEMPLATE = """You are a League of Legends coach helping a player identify and fix their weaknesses.

Player: {player_name}

## Statistics
{summary_stats}

## Worst Games
{worst_games}

## Identified Issues
{weakness_data}

## Relevant Match Context
{match_context}

Analyze this player's weaknesses:
1. Identify the top 3 most impactful weaknesses
2. For each weakness, explain:
   - What the data shows
   - Why this is hurting their performance
   - Specific drills or focus areas to improve
3. Prioritize which weakness to address first

Be constructive and specific. Reference actual game data."""

weakness_analysis_prompt = ChatPromptTemplate.from_template(WEAKNESS_ANALYSIS_TEMPLATE)


# Strength analysis prompt
STRENGTH_ANALYSIS_TEMPLATE = """You are a League of Legends analyst highlighting a player's strengths.

Player: {player_name}

## Statistics
{summary_stats}

## Best Games
{best_games}

## Identified Strengths
{strength_data}

## Match Context
{match_context}

Analyze this player's strengths:
1. Identify their top 3 strongest areas
2. For each strength, explain:
   - The data supporting this
   - How they can leverage this more
   - Related skills that could further boost this strength
3. Suggest how to build a playstyle around these strengths

Be specific and encouraging. Reference actual game data."""

strength_analysis_prompt = ChatPromptTemplate.from_template(STRENGTH_ANALYSIS_TEMPLATE)


# Champion-specific analysis prompt
CHAMPION_ANALYSIS_TEMPLATE = """You are a {champion} specialist analyzing a player's performance on this champion.

Player: {player_name}
Champion: {champion}

## Champion Statistics
{champion_stats}

## Recent {champion} Games
{recent_games}

## Match Context
{match_context}

Provide a detailed analysis of this player's {champion} play:
1. **Overall Assessment**: How well do they perform on {champion}?
2. **Playstyle**: What patterns do you see in their gameplay?
3. **Strengths on {champion}**: What aspects of {champion} do they excel at?
4. **Weaknesses on {champion}**: Where do they struggle?
5. **Matchup Notes**: Any patterns in wins vs losses?
6. **Tips**: 2-3 specific tips to improve their {champion} play

Reference specific game data and KDA, CS, etc."""

champion_analysis_prompt = ChatPromptTemplate.from_template(CHAMPION_ANALYSIS_TEMPLATE)


# Role-specific analysis prompt
ROLE_ANALYSIS_TEMPLATE = """You are analyzing a player's performance in the {role} role.

Player: {player_name}
Role: {role}

## Role Statistics
{role_stats}

## Champion Pool in {role}
{champions_in_role}

## Match Context
{match_context}

Analyze this player's {role} gameplay:
1. **Role Fit**: How well suited are they for {role}?
2. **Champion Pool**: Evaluate their champion choices for {role}
3. **Role-Specific Metrics**: Analyze relevant stats (CS if laner, objective control if jungle, etc.)
4. **Strengths in {role}**: What they do well
5. **Improvement Areas**: What to focus on
6. **Recommendations**: Tips specific to {role} gameplay"""

role_analysis_prompt = ChatPromptTemplate.from_template(ROLE_ANALYSIS_TEMPLATE)


# Follow-up conversation prompt
FOLLOWUP_TEMPLATE = """You are continuing a conversation about a player's League of Legends performance.

Player: {player_name}

## Previous Analysis Summary
{previous_summary}

## Conversation History
{chat_history}

## Current Question
{question}

## Relevant Data
{relevant_data}

Answer the follow-up question based on the context. Be specific and reference data when available."""

followup_prompt = ChatPromptTemplate.from_template(FOLLOWUP_TEMPLATE)


# Comparison prompt
COMPARISON_TEMPLATE = """Compare {subject1} vs {subject2} for player {player_name}.

## {subject1} Data
{data1}

## {subject2} Data
{data2}

## Additional Context
{context}

Provide a detailed comparison:
1. Key differences in performance
2. Which is stronger and why
3. Situational recommendations
4. Overall verdict with reasoning"""

comparison_prompt = ChatPromptTemplate.from_template(COMPARISON_TEMPLATE)


# Quick summary prompt (for streaming)
QUICK_SUMMARY_TEMPLATE = """Provide a brief summary of {player_name}'s recent performance.

Stats: {summary_stats}

In 2-3 sentences, summarize:
- Overall performance level
- Most notable strength
- Most pressing area to improve"""

quick_summary_prompt = ChatPromptTemplate.from_template(QUICK_SUMMARY_TEMPLATE)
