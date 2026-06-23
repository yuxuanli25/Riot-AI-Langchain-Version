# LoL Match Analyzer v3.0

AI-powered League of Legends match analysis with **LangChain Agent** for intelligent, tool-calling analysis.

## Features

### Core Capabilities
- **Riot API Integration**: Fetches player data and match history
- **Statistical Analysis**: Comprehensive performance metrics
- **RAG Pipeline**: Semantic chunking with rich metadata and reranking
- **LLM Analysis**: AI-generated performance insights

### LangChain Agent (New in v3.0)
- **OpenAI Functions Agent**: Automatic tool selection based on query
- **14 Specialized Tools**: Fetch, analysis, and retrieval tools
- **Conversation Memory**: Multi-turn follow-up questions
- **Streaming Support**: Real-time analysis updates via SSE
- **Session Management**: Track and manage analysis sessions

## Quick Start

### 1. Install Dependencies

```bash
cd lol-mvp
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API Keys

Create `.env` file:
```
RIOT_API_KEY=your_riot_api_key
OPENAI_API_KEY=your_openai_api_key
```

Get your Riot API key from: https://developer.riotgames.com/

### 3. Run the Server

```bash
uvicorn app.main:app --reload
```

Open http://localhost:8000 in your browser.

## API Endpoints

### LangChain Agent Endpoints (v3.0)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/lc/analyze` | POST | Run LangChain agent analysis |
| `/lc/followup` | POST | Continue conversation |
| `/lc/stream` | POST | Streaming analysis (SSE) |
| `/sessions` | GET | List all sessions |
| `/sessions/{id}` | GET | Get session details |
| `/sessions/{id}` | DELETE | Delete session |

### Legacy Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/analyze` | GET | Basic analysis |
| `/agent/analyze` | POST | Legacy agent analysis |
| `/agent/followup` | POST | Legacy follow-up |

## Project Structure

```
lol-mvp/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── riot_api.py          # Riot API integration
│   ├── analysis.py          # Statistical analysis
│   ├── rag.py               # RAG pipeline (semantic chunks + reranking)
│   ├── llm.py               # OpenAI LLM integration
│   │
│   ├── # LangChain Components (v3.0)
│   ├── langchain_config.py  # LangChain configuration
│   ├── schemas.py           # Pydantic schemas
│   ├── lc_agent.py          # LangChain agent
│   ├── lc_memory.py         # Session memory manager
│   ├── lc_prompts.py        # Prompt templates
│   ├── lc_chains.py         # Analysis chains
│   │
│   ├── lc_tools/            # LangChain tools
│   │   ├── __init__.py
│   │   ├── fetch_tools.py   # Data fetching tools
│   │   ├── analysis_tools.py # Analysis tools
│   │   ├── retrieval_tools.py # RAG retrieval tools
│   │   └── toolkit.py       # Tool registry
│   │
│   ├── # Legacy Components
│   ├── agent.py             # Legacy agent
│   ├── router.py            # Query router
│   ├── memory.py            # Legacy memory
│   └── tools/               # Legacy tools
│
├── static/
│   └── index.html           # Frontend UI
│
├── data/
│   └── matches/             # Cached match data
│
├── chroma_db/               # Vector store
├── requirements.txt
├── .env
└── README.md
```

## LangChain Tools

### Fetch Tools
- `get_player_info` - Get player PUUID
- `fetch_player_matches` - Fetch match history
- `get_match_details` - Get specific match details

### Analysis Tools
- `compute_player_statistics` - Compute comprehensive stats
- `get_best_and_worst_games` - Find standout performances
- `analyze_champion_performance` - Champion-specific analysis
- `analyze_role_performance` - Role-specific analysis
- `compare_champions` - Compare two champions
- `identify_weaknesses` - Find areas to improve
- `identify_strengths` - Find strong points

### Retrieval Tools
- `retrieve_match_context` - Semantic search with reranking
- `search_match_patterns` - Find specific patterns
- `get_match_narrative` - Get match story
- `compare_winning_vs_losing` - Win/loss pattern comparison

## Example Queries

```
"Analyze my recent performance"
"What are my weaknesses?"
"How am I doing on Jinx?"
"Compare my performance on Mid vs Top"
"Show games where I had high deaths"
"What champions should I play more?"
```

## Tech Stack

- **Backend**: Python, FastAPI, Uvicorn
- **AI/ML**: 
  - LangChain (Agent, Tools, Memory, Chains)
  - OpenAI GPT-4o-mini
  - OpenAI text-embedding-3-small
- **Vector Store**: ChromaDB
- **External API**: Riot Games API
- **Frontend**: HTML, CSS, JavaScript

## Version History

- **v3.0**: LangChain agent with tools, memory, chains, and streaming
- **v2.0**: Tool-calling agent with semantic RAG
- **v1.0**: Basic MVP with RAG pipeline
