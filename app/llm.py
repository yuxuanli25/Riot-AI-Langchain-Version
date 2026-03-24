import os
import json
from typing import List
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DEFAULT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are an expert League of Legends analyst. Your job is to analyze a player's recent match performance and provide actionable insights.

You will be given:
1. Structured statistics summarizing the player's last 20 matches
2. Retrieved context from individual match data

Based on this information, provide a comprehensive performance summary that includes:
1. Overall Performance Assessment
2. Key Strengths
3. Areas for Improvement
4. Champion and Role Trends
5. Specific Actionable Recommendations

Be specific and data-driven in your analysis. Reference actual numbers and patterns from the data.
Keep your response concise but insightful."""


async def call_llm(
    system_prompt: str,
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
    max_tokens: int = 1500,
) -> str:
    """
    Generic LLM call function for agent tools.
    
    Args:
        system_prompt: System message
        user_prompt: User message
        model: Model to use
        temperature: Sampling temperature
        max_tokens: Max tokens in response
        
    Returns:
        LLM response text
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content


def build_prompt(summary_stats: dict, match_stats: List[dict], rag_context: str) -> str:
    """Build the user prompt with all context."""
    
    stats_json = json.dumps(summary_stats, indent=2)
    
    recent_matches = []
    for m in match_stats[:5]:
        recent_matches.append(
            f"- {m['champion']} ({m['role']}): {'Win' if m['win'] else 'Loss'}, "
            f"KDA: {m['kills']}/{m['deaths']}/{m['assists']} ({m['kda']}), "
            f"CS/min: {m['cs_per_min']}, Dmg/min: {m['damage_per_min']}"
        )
    recent_matches_str = "\n".join(recent_matches)
    
    prompt = f"""## Player Statistics Summary (Last {summary_stats.get('total_matches', 20)} Matches)

```json
{stats_json}
```

## Recent Match Details
{recent_matches_str}

## Retrieved Match Context
{rag_context}

---

Please analyze this player's performance and provide:
1. **Overall Performance**: How is the player performing overall?
2. **Strengths**: What does this player do well?
3. **Weaknesses**: Where does this player struggle?
4. **Champion Trends**: What patterns emerge from their champion pool?
5. **Recommendations**: What specific improvements would help this player climb?
"""
    return prompt


async def generate_summary(
    summary_stats: dict,
    match_stats: List[dict],
    rag_context: str,
    model: str = "gpt-4o-mini"
) -> str:
    """Generate LLM performance summary."""
    
    user_prompt = build_prompt(summary_stats, match_stats, rag_context)
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.7,
        max_tokens=1500
    )
    
    return response.choices[0].message.content
