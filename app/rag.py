import os
import json
from pathlib import Path
from typing import List
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHROMA_PERSIST_DIR = Path(__file__).parent.parent / "data" / "chroma"


def match_to_document(match: dict, puuid: str) -> str:
    """Convert a match JSON into a readable text document."""
    info = match.get("info", {})
    metadata = match.get("metadata", {})
    match_id = metadata.get("matchId", "unknown")
    
    player = None
    for p in info.get("participants", []):
        if p.get("puuid") == puuid:
            player = p
            break
    
    if not player:
        return ""
    
    game_duration = info.get("gameDuration", 0) / 60
    
    kills = player.get("kills", 0)
    deaths = player.get("deaths", 0)
    assists = player.get("assists", 0)
    total_cs = player.get("totalMinionsKilled", 0) + player.get("neutralMinionsKilled", 0)
    
    doc = f"""Match ID: {match_id}
Champion: {player.get("championName", "Unknown")}
Role: {player.get("teamPosition", "Unknown")}
Result: {"Victory" if player.get("win") else "Defeat"}
Game Duration: {game_duration:.1f} minutes

Performance:
- KDA: {kills}/{deaths}/{assists}
- CS: {total_cs} ({total_cs/max(game_duration, 1):.1f}/min)
- Gold Earned: {player.get("goldEarned", 0)}
- Damage to Champions: {player.get("totalDamageDealtToChampions", 0)}
- Vision Score: {player.get("visionScore", 0)}

Combat Stats:
- Largest Killing Spree: {player.get("largestKillingSpree", 0)}
- Double Kills: {player.get("doubleKills", 0)}
- Triple Kills: {player.get("tripleKills", 0)}
- Quadra Kills: {player.get("quadraKills", 0)}
- Penta Kills: {player.get("pentaKills", 0)}
- First Blood: {"Yes" if player.get("firstBloodKill") else "No"}

Objectives:
- Turret Kills: {player.get("turretKills", 0)}
- Dragon Kills: {player.get("dragonKills", 0)}
- Baron Kills: {player.get("baronKills", 0)}

Items: {", ".join(str(player.get(f"item{i}", 0)) for i in range(7) if player.get(f"item{i}", 0) > 0)}
"""
    return doc


def chunk_document(doc: str, chunk_size: int = 500) -> List[str]:
    """Split document into smaller chunks."""
    lines = doc.strip().split("\n")
    chunks = []
    current_chunk = []
    current_size = 0
    
    for line in lines:
        line_size = len(line)
        if current_size + line_size > chunk_size and current_chunk:
            chunks.append("\n".join(current_chunk))
            current_chunk = []
            current_size = 0
        current_chunk.append(line)
        current_size += line_size
    
    if current_chunk:
        chunks.append("\n".join(current_chunk))
    
    return chunks


class MatchRAG:
    def __init__(self, collection_name: str = "lol_matches"):
        CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
        
        self.client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
        
        self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=OPENAI_API_KEY,
            model_name="text-embedding-3-small"
        )
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn
        )
    
    def clear_collection(self):
        """Clear all documents from the collection."""
        try:
            self.client.delete_collection(self.collection.name)
            self.collection = self.client.create_collection(
                name=self.collection.name,
                embedding_function=self.embedding_fn
            )
        except Exception:
            pass
    
    def index_matches(self, matches: List[dict], puuid: str):
        """Index match documents into the vector store."""
        self.clear_collection()
        
        all_chunks = []
        all_ids = []
        all_metadata = []
        
        for i, match in enumerate(matches):
            doc = match_to_document(match, puuid)
            if not doc:
                continue
            
            chunks = chunk_document(doc)
            match_id = match.get("metadata", {}).get("matchId", f"match_{i}")
            
            for j, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_ids.append(f"{match_id}_chunk_{j}")
                all_metadata.append({
                    "match_id": match_id,
                    "chunk_index": j,
                    "source": "match_data"
                })
        
        if all_chunks:
            self.collection.add(
                documents=all_chunks,
                ids=all_ids,
                metadatas=all_metadata
            )
    
    def retrieve(self, query: str, n_results: int = 5) -> List[str]:
        """Retrieve relevant match context for a query."""
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results
        )
        
        documents = results.get("documents", [[]])[0]
        return documents


def build_rag_context(matches: List[dict], puuid: str, query: str = "Summarize this player's recent match performance") -> str:
    """
    Build RAG context from matches.
    Returns concatenated relevant documents.
    """
    rag = MatchRAG()
    rag.index_matches(matches, puuid)
    
    relevant_docs = rag.retrieve(query, n_results=5)
    
    context = "\n\n---\n\n".join(relevant_docs)
    return context
