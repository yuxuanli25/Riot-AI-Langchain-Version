"""Query router for mapping user queries to task types."""
import re
from typing import Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class RouteResult:
    """Result of query routing."""
    task_type: str
    champion: Optional[str] = None
    role: Optional[str] = None
    compare_window: Optional[int] = None
    is_followup: bool = False


CHAMPION_NAMES = [
    "aatrox", "ahri", "akali", "akshan", "alistar", "amumu", "anivia", "annie",
    "aphelios", "ashe", "aurelion sol", "azir", "bard", "bel'veth", "blitzcrank",
    "brand", "braum", "briar", "caitlyn", "camille", "cassiopeia", "cho'gath",
    "corki", "darius", "diana", "draven", "dr. mundo", "ekko", "elise", "evelynn",
    "ezreal", "fiddlesticks", "fiora", "fizz", "galio", "gangplank", "garen",
    "gnar", "gragas", "graves", "gwen", "hecarim", "heimerdinger", "illaoi",
    "irelia", "ivern", "janna", "jarvan iv", "jax", "jayce", "jhin", "jinx",
    "k'sante", "kai'sa", "kalista", "karma", "karthus", "kassadin", "katarina",
    "kayle", "kayn", "kennen", "kha'zix", "kindred", "kled", "kog'maw", "leblanc",
    "lee sin", "leona", "lillia", "lissandra", "lucian", "lulu", "lux", "malphite",
    "malzahar", "maokai", "master yi", "milio", "miss fortune", "mordekaiser",
    "morgana", "naafiri", "nami", "nasus", "nautilus", "neeko", "nidalee", "nilah",
    "nocturne", "nunu", "olaf", "orianna", "ornn", "pantheon", "poppy", "pyke",
    "qiyana", "quinn", "rakan", "rammus", "rek'sai", "rell", "renata glasc",
    "renekton", "rengar", "riven", "rumble", "ryze", "samira", "sejuani", "senna",
    "seraphine", "sett", "shaco", "shen", "shyvana", "singed", "sion", "sivir",
    "skarner", "sona", "soraka", "swain", "sylas", "syndra", "tahm kench", "taliyah",
    "talon", "taric", "teemo", "thresh", "tristana", "trundle", "tryndamere",
    "twisted fate", "twitch", "udyr", "urgot", "varus", "vayne", "veigar", "vel'koz",
    "vex", "vi", "viego", "viktor", "vladimir", "volibear", "warwick", "wukong",
    "xayah", "xerath", "xin zhao", "yasuo", "yone", "yorick", "yuumi", "zac",
    "zed", "zeri", "ziggs", "zilean", "zoe", "zyra", "smolder", "hwei", "aurora"
]

ROLE_KEYWORDS = {
    "top": ["top", "top lane", "toplane"],
    "jungle": ["jungle", "jungler", "jg", "jng"],
    "mid": ["mid", "middle", "midlane", "mid lane"],
    "adc": ["adc", "bot", "bottom", "botlane", "bot lane", "marksman", "ad carry"],
    "support": ["support", "sup", "supp"],
}

TASK_PATTERNS = {
    "weakness_analysis": [
        r"weakness", r"weak point", r"struggle", r"bad at", r"improve",
        r"problem", r"issue", r"failing", r"dying", r"deaths",
        r"what.*(wrong|bad)", r"why.*(losing|lose)",
    ],
    "strength_analysis": [
        r"strength", r"good at", r"best", r"excel", r"strong",
        r"carry", r"doing well", r"success",
    ],
    "champion_specific_analysis": [
        r"on\s+\w+", r"playing\s+\w+", r"as\s+\w+", r"\w+\s+performance",
    ],
    "role_specific_analysis": [
        r"as\s+(top|jungle|mid|adc|support|bot)",
        r"(top|jungle|mid|adc|support|bot)\s+performance",
        r"when\s+(playing\s+)?(top|jungle|mid|adc|support|bot)",
    ],
    "trend_comparison": [
        r"trend", r"over time", r"improving", r"getting (better|worse)",
        r"progress", r"recent(ly)?", r"compared to",
    ],
    "best_worst_games": [
        r"best game", r"worst game", r"best match", r"worst match",
        r"pop off", r"int", r"feed", r"carry game",
    ],
    "follow_up_qa": [
        r"which match", r"what game", r"show me", r"example",
        r"evidence", r"support", r"prove", r"more detail",
    ],
}


def extract_champion(query: str) -> Optional[str]:
    """Extract champion name from query if mentioned."""
    query_lower = query.lower()
    
    for champ in CHAMPION_NAMES:
        if champ in query_lower:
            return champ.title()
        champ_parts = champ.split()
        if len(champ_parts) > 1:
            joined = "".join(champ_parts)
            if joined in query_lower.replace(" ", ""):
                return champ.title()
    
    return None


def extract_role(query: str) -> Optional[str]:
    """Extract role from query if mentioned."""
    query_lower = query.lower()
    
    for role, keywords in ROLE_KEYWORDS.items():
        for kw in keywords:
            if kw in query_lower:
                return role.upper()
    
    return None


def extract_compare_window(query: str) -> Optional[int]:
    """Extract comparison window (number of games) if mentioned."""
    patterns = [
        r"last\s+(\d+)\s+games?",
        r"(\d+)\s+games?",
        r"past\s+(\d+)",
    ]
    
    for pattern in patterns:
        match = re.search(pattern, query.lower())
        if match:
            return int(match.group(1))
    
    return None


def route_query(query: str, has_session: bool = False) -> RouteResult:
    """
    Route a user query to the appropriate task type.
    
    Args:
        query: User's natural language query
        has_session: Whether this is a follow-up (session exists)
        
    Returns:
        RouteResult with task_type and extracted entities
    """
    query_lower = query.lower()
    
    champion = extract_champion(query)
    role = extract_role(query)
    compare_window = extract_compare_window(query)
    
    if has_session:
        for pattern in TASK_PATTERNS["follow_up_qa"]:
            if re.search(pattern, query_lower):
                return RouteResult(
                    task_type="follow_up_qa",
                    champion=champion,
                    role=role,
                    compare_window=compare_window,
                    is_followup=True
                )
    
    if champion:
        for pattern in TASK_PATTERNS["champion_specific_analysis"]:
            if re.search(pattern, query_lower):
                return RouteResult(
                    task_type="champion_specific_analysis",
                    champion=champion,
                    role=role,
                    compare_window=compare_window
                )
    
    if role:
        for pattern in TASK_PATTERNS["role_specific_analysis"]:
            if re.search(pattern, query_lower):
                return RouteResult(
                    task_type="role_specific_analysis",
                    champion=champion,
                    role=role,
                    compare_window=compare_window
                )
    
    for pattern in TASK_PATTERNS["weakness_analysis"]:
        if re.search(pattern, query_lower):
            return RouteResult(
                task_type="weakness_analysis",
                champion=champion,
                role=role,
                compare_window=compare_window
            )
    
    for pattern in TASK_PATTERNS["strength_analysis"]:
        if re.search(pattern, query_lower):
            return RouteResult(
                task_type="strength_analysis",
                champion=champion,
                role=role,
                compare_window=compare_window
            )
    
    for pattern in TASK_PATTERNS["trend_comparison"]:
        if re.search(pattern, query_lower):
            return RouteResult(
                task_type="trend_comparison",
                champion=champion,
                role=role,
                compare_window=compare_window
            )
    
    for pattern in TASK_PATTERNS["best_worst_games"]:
        if re.search(pattern, query_lower):
            return RouteResult(
                task_type="best_worst_games",
                champion=champion,
                role=role,
                compare_window=compare_window
            )
    
    if champion:
        return RouteResult(
            task_type="champion_specific_analysis",
            champion=champion,
            role=role,
            compare_window=compare_window
        )
    
    if role:
        return RouteResult(
            task_type="role_specific_analysis",
            champion=champion,
            role=role,
            compare_window=compare_window
        )
    
    return RouteResult(
        task_type="general_summary",
        champion=champion,
        role=role,
        compare_window=compare_window
    )
