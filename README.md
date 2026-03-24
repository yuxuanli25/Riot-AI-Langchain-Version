# LoL Match Analyzer - AI Agent

AI-powered League of Legends match analysis using a tool-calling agent architecture with Riot API, RAG, and OpenAI.

## Features

### Core Analysis
- Fetches last 20 matches from Riot API (NA server)
- Computes detailed performance statistics
- Uses RAG pipeline with ChromaDB for match context retrieval
- Generates AI-powered performance summaries using GPT-4o-mini

### Agent Capabilities (v2.0)
- **Query-aware analysis**: Routes queries to appropriate analysis type
- **Automatic match selection**: Identifies best, worst, and representative games
- **Dynamic analysis dimensions**: Role-specific and champion-specific breakdowns
- **Multi-turn follow-up Q&A**: Session memory for contextual conversations
- **Agent trace**: Transparent execution steps for debugging

### Supported Query Types
| Query Type | Example |
|------------|---------|
| General Summary | "Analyze this player" |
| Weakness Analysis | "What are my weaknesses?" |
| Strength Analysis | "What do I do well?" |
| Champion Analysis | "How am I doing on Jinx?" |
| Role Analysis | "Analyze my jungle performance" |
| Trend Comparison | "Am I improving over time?" |
| Best/Worst Games | "Show my best and worst games" |
| Follow-up Q&A | "Which matches support that?" |

## Setup

### 1. Install dependencies

```bash
cd lol-mvp
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and add your API keys:

```
RIOT_API_KEY=your_riot_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
```

**Get API Keys:**
- Riot API Key: https://developer.riotgames.com/
- OpenAI API Key: https://platform.openai.com/api-keys

### 3. Run the server

```bash
uvicorn app.main:app --reload
```

The app will be available at http://localhost:8000

## Usage

1. Open http://localhost:8000 in your browser
2. Enter a player's Game Name and Tag Line
3. Enter a natural language query (or leave blank for general analysis)
4. Click "Analyze" and wait for results
5. Use the follow-up box to ask additional questions

## API Endpoints

### POST /agent/analyze

Agent-powered initial analysis.

**Request:**
```json
{
  "game_name": "Faker",
  "tag_line": "KR1",
  "query": "Analyze my weaknesses"
}
```

**Response:**
```json
{
  "session_id": "abc123",
  "player": {...},
  "task_type": "weakness_analysis",
  "summary_stats": {...},
  "match_stats": [...],
  "selected_matches": {
    "best_games": [...],
    "worst_games": [...],
    "representative_games": [...]
  },
  "role_breakdown": {...},
  "champion_breakdown": {...},
  "agent_trace": [...],
  "llm_summary": "..."
}
```

### POST /agent/followup

Handle follow-up questions.

**Request:**
```json
{
  "session_id": "abc123",
  "query": "Which matches support that conclusion?"
}
```

**Response:**
```json
{
  "session_id": "abc123",
  "task_type": "follow_up_qa",
  "agent_trace": [...],
  "answer": "..."
}
```

### GET /analyze (Legacy)

Original simple analysis endpoint (still supported).

### GET /health

Health check endpoint.

## Project Structure

```
lol-mvp/
├── app/
│   ├── main.py           # FastAPI application
│   ├── agent.py          # Tool-calling agent
│   ├── router.py         # Query routing
│   ├── memory.py         # Session management
│   ├── riot_api.py       # Riot API integration
│   ├── analysis.py       # Statistics computation
│   ├── rag.py            # RAG pipeline
│   ├── llm.py            # LLM integration
│   └── tools/
│       ├── fetch_tools.py      # Data fetching tools
│       ├── analysis_tools.py   # Analysis tools
│       ├── retrieval_tools.py  # RAG retrieval tools
│       └── summary_tools.py    # LLM summary tools
├── data/
│   ├── matches/          # Cached match JSON files
│   └── chroma/           # Vector store
├── static/
│   └── index.html        # Frontend UI
├── requirements.txt
├── .env
└── README.md
```

## Architecture

```
User Query
    ↓
┌─────────────────────────────────────────────┐
│  Router: Route query to task type           │
│  Extract: champion, role, compare window    │
└─────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────┐
│  Fetch Tools: Get matches from Riot API     │
└─────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────┐
│  Analysis Tools:                            │
│  - Compute match stats                      │
│  - Compute summary stats                    │
│  - Select best/worst/representative games   │
│  - Get role/champion breakdowns             │
└─────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────┐
│  Retrieval Tools: RAG context retrieval     │
└─────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────┐
│  Summary Tools: Generate task-specific      │
│  LLM summary based on routed task type      │
└─────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────┐
│  Memory: Store session for follow-ups       │
└─────────────────────────────────────────────┘
    ↓
Response with agent_trace
```

## Notes

- Match data is cached locally in `data/matches/` to avoid repeated API calls
- Sessions are stored in memory (cleared on server restart)
- Riot API development keys expire after 24 hours
- The agent trace shows execution steps for transparency
