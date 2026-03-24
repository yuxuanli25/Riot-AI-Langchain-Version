# LoL Match Analyzer MVP

AI-powered League of Legends match analysis using Riot API, RAG, and OpenAI.

## Features

- Fetches last 20 matches from Riot API (NA server)
- Computes detailed performance statistics
- Uses RAG pipeline with ChromaDB for match context retrieval
- Generates AI-powered performance summaries using GPT-4o-mini

## Setup

### 1. Install dependencies

```bash
cd lol-mvp
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Edit the `.env` file with your API keys:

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
2. Enter a player's Game Name and Tag Line (e.g., "Faker" and "KR1")
3. Click "Analyze" and wait for the results

## API Endpoints

### GET /analyze

Analyze a player's recent matches.

**Parameters:**
- `game_name` (required): Player's game name
- `tag_line` (required): Player's tag line

**Response:**
```json
{
  "player": {
    "game_name": "string",
    "tag_line": "string",
    "puuid": "string"
  },
  "summary_stats": {
    "winrate": 55.0,
    "average_kda": 3.2,
    ...
  },
  "match_stats": [...],
  "llm_summary": "AI-generated analysis..."
}
```

### GET /health

Health check endpoint.

## Project Structure

```
lol-mvp/
├── app/
│   ├── main.py        # FastAPI application
│   ├── riot_api.py    # Riot API integration
│   ├── analysis.py    # Match statistics computation
│   ├── rag.py         # RAG pipeline with ChromaDB
│   └── llm.py         # OpenAI LLM integration
├── data/
│   └── matches/       # Cached match JSON files
├── static/
│   └── index.html     # Frontend UI
├── requirements.txt
├── .env
└── README.md
```

## Notes

- Match data is cached locally in `data/matches/` to avoid repeated API calls
- The Riot API has rate limits; the code includes retry logic with exponential backoff
- For production use, consider using a production Riot API key (higher rate limits)
