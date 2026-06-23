"""RAG pipeline with semantic chunking and reranking."""
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHROMA_PERSIST_DIR = Path(__file__).parent.parent / "data" / "chroma"

client = OpenAI(api_key=OPENAI_API_KEY)


@dataclass
class SemanticChunk:
    """A semantically meaningful chunk with rich metadata."""
    text: str
    match_id: str
    section_type: str  # overview, performance, combat, objectives, items
    champion: str
    role: str
    win: bool
    kda: float
    game_duration: float


def extract_player_data(match: dict, puuid: str) -> Optional[dict]:
    """Extract player-specific data from match JSON."""
    info = match.get("info", {})
    metadata = match.get("metadata", {})
    
    player = None
    for p in info.get("participants", []):
        if p.get("puuid") == puuid:
            player = p
            break
    
    if not player:
        return None
    
    kills = player.get("kills", 0)
    deaths = player.get("deaths", 0)
    assists = player.get("assists", 0)
    kda = (kills + assists) / max(deaths, 1)
    game_duration = info.get("gameDuration", 0) / 60
    total_cs = player.get("totalMinionsKilled", 0) + player.get("neutralMinionsKilled", 0)
    
    return {
        "match_id": metadata.get("matchId", "unknown"),
        "champion": player.get("championName", "Unknown"),
        "role": player.get("teamPosition", "UNKNOWN"),
        "win": player.get("win", False),
        "kills": kills,
        "deaths": deaths,
        "assists": assists,
        "kda": round(kda, 2),
        "game_duration": round(game_duration, 1),
        "cs": total_cs,
        "cs_per_min": round(total_cs / max(game_duration, 1), 1),
        "gold": player.get("goldEarned", 0),
        "damage": player.get("totalDamageDealtToChampions", 0),
        "vision": player.get("visionScore", 0),
        "killing_spree": player.get("largestKillingSpree", 0),
        "double_kills": player.get("doubleKills", 0),
        "triple_kills": player.get("tripleKills", 0),
        "quadra_kills": player.get("quadraKills", 0),
        "penta_kills": player.get("pentaKills", 0),
        "first_blood": player.get("firstBloodKill", False),
        "turrets": player.get("turretKills", 0),
        "dragons": player.get("dragonKills", 0),
        "barons": player.get("baronKills", 0),
    }


def create_semantic_chunks(player_data: dict) -> List[SemanticChunk]:
    """
    Create semantically meaningful chunks from player data.
    Each chunk represents a distinct aspect of the match.
    """
    chunks = []
    base_metadata = {
        "match_id": player_data["match_id"],
        "champion": player_data["champion"],
        "role": player_data["role"],
        "win": player_data["win"],
        "kda": player_data["kda"],
        "game_duration": player_data["game_duration"],
    }
    
    # Chunk 1: Overview - Match context and result
    overview_text = (
        f"Match {player_data['match_id']}: "
        f"Played {player_data['champion']} in {player_data['role']} position. "
        f"Result: {'Victory' if player_data['win'] else 'Defeat'}. "
        f"Game lasted {player_data['game_duration']} minutes. "
        f"Final KDA: {player_data['kills']}/{player_data['deaths']}/{player_data['assists']} "
        f"({player_data['kda']} KDA ratio)."
    )
    chunks.append(SemanticChunk(
        text=overview_text,
        section_type="overview",
        **base_metadata
    ))
    
    # Chunk 2: Performance - Core stats
    performance_text = (
        f"Performance in match {player_data['match_id']} as {player_data['champion']}: "
        f"CS: {player_data['cs']} total ({player_data['cs_per_min']}/min). "
        f"Gold earned: {player_data['gold']}. "
        f"Damage to champions: {player_data['damage']}. "
        f"Vision score: {player_data['vision']}. "
        f"{'Won' if player_data['win'] else 'Lost'} the game."
    )
    chunks.append(SemanticChunk(
        text=performance_text,
        section_type="performance",
        **base_metadata
    ))
    
    # Chunk 3: Combat - Kill-related stats
    multi_kills = []
    if player_data['double_kills'] > 0:
        multi_kills.append(f"{player_data['double_kills']} double kills")
    if player_data['triple_kills'] > 0:
        multi_kills.append(f"{player_data['triple_kills']} triple kills")
    if player_data['quadra_kills'] > 0:
        multi_kills.append(f"{player_data['quadra_kills']} quadra kills")
    if player_data['penta_kills'] > 0:
        multi_kills.append(f"{player_data['penta_kills']} penta kills")
    
    combat_text = (
        f"Combat performance in match {player_data['match_id']} as {player_data['champion']}: "
        f"Largest killing spree: {player_data['killing_spree']}. "
        f"{'Got first blood. ' if player_data['first_blood'] else ''}"
        f"Multi-kills: {', '.join(multi_kills) if multi_kills else 'None'}. "
        f"Deaths: {player_data['deaths']} in {player_data['game_duration']} minutes."
    )
    chunks.append(SemanticChunk(
        text=combat_text,
        section_type="combat",
        **base_metadata
    ))
    
    # Chunk 4: Objectives - Map control
    objectives_text = (
        f"Objective contribution in match {player_data['match_id']} as {player_data['champion']}: "
        f"Turrets destroyed: {player_data['turrets']}. "
        f"Dragons secured: {player_data['dragons']}. "
        f"Barons secured: {player_data['barons']}. "
        f"Vision score: {player_data['vision']}."
    )
    chunks.append(SemanticChunk(
        text=objectives_text,
        section_type="objectives",
        **base_metadata
    ))
    
    return chunks


def match_to_semantic_chunks(match: dict, puuid: str) -> List[SemanticChunk]:
    """Convert a match to semantic chunks."""
    player_data = extract_player_data(match, puuid)
    if not player_data:
        return []
    return create_semantic_chunks(player_data)


def match_to_document(match: dict, puuid: str) -> str:
    """Legacy function: Convert a match JSON into a readable text document."""
    player_data = extract_player_data(match, puuid)
    if not player_data:
        return ""
    
    return f"""Match ID: {player_data['match_id']}
Champion: {player_data['champion']}
Role: {player_data['role']}
Result: {"Victory" if player_data['win'] else "Defeat"}
Game Duration: {player_data['game_duration']} minutes

Performance:
- KDA: {player_data['kills']}/{player_data['deaths']}/{player_data['assists']}
- CS: {player_data['cs']} ({player_data['cs_per_min']}/min)
- Gold Earned: {player_data['gold']}
- Damage to Champions: {player_data['damage']}
- Vision Score: {player_data['vision']}

Combat Stats:
- Largest Killing Spree: {player_data['killing_spree']}
- Double Kills: {player_data['double_kills']}
- Triple Kills: {player_data['triple_kills']}
- Quadra Kills: {player_data['quadra_kills']}
- Penta Kills: {player_data['penta_kills']}
- First Blood: {"Yes" if player_data['first_blood'] else "No"}

Objectives:
- Turret Kills: {player_data['turrets']}
- Dragon Kills: {player_data['dragons']}
- Baron Kills: {player_data['barons']}
"""


def chunk_document(doc: str, chunk_size: int = 500) -> List[str]:
    """Legacy function: Split document into smaller chunks."""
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


class Reranker:
    """LLM-based reranker for improving retrieval quality."""
    
    @staticmethod
    def rerank(query: str, documents: List[str], top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Rerank documents based on relevance to query using LLM.
        Returns list of (document, score) tuples sorted by relevance.
        """
        if not documents:
            return []
        
        if len(documents) <= top_k:
            return [(doc, 1.0) for doc in documents]
        
        # Build scoring prompt
        docs_text = "\n\n".join([
            f"[Document {i+1}]\n{doc}" 
            for i, doc in enumerate(documents)
        ])
        
        prompt = f"""You are a relevance scoring assistant. Score each document's relevance to the query.

Query: {query}

Documents:
{docs_text}

For each document, output a relevance score from 0.0 to 1.0.
Output format (one per line): document_number:score
Example:
1:0.85
2:0.42
3:0.91

Scores only, no explanations:"""

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=200
            )
            
            scores_text = response.choices[0].message.content.strip()
            scores = {}
            
            for line in scores_text.split("\n"):
                line = line.strip()
                if ":" in line:
                    parts = line.split(":")
                    try:
                        doc_num = int(parts[0].strip()) - 1
                        score = float(parts[1].strip())
                        if 0 <= doc_num < len(documents):
                            scores[doc_num] = min(max(score, 0.0), 1.0)
                    except (ValueError, IndexError):
                        continue
            
            # Create scored list
            scored_docs = []
            for i, doc in enumerate(documents):
                score = scores.get(i, 0.5)  # Default score if not parsed
                scored_docs.append((doc, score))
            
            # Sort by score descending
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            
            return scored_docs[:top_k]
            
        except Exception as e:
            # Fallback: return original order
            return [(doc, 1.0) for doc in documents[:top_k]]


class MatchRAG:
    """RAG system with semantic chunking and reranking."""
    
    def __init__(self, collection_name: str = "lol_matches_v2"):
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
        
        self.reranker = Reranker()
    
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
        """Index match documents using semantic chunking."""
        self.clear_collection()
        
        all_chunks = []
        all_ids = []
        all_metadata = []
        
        for match in matches:
            semantic_chunks = match_to_semantic_chunks(match, puuid)
            
            for i, chunk in enumerate(semantic_chunks):
                all_chunks.append(chunk.text)
                all_ids.append(f"{chunk.match_id}_{chunk.section_type}")
                all_metadata.append({
                    "match_id": chunk.match_id,
                    "section_type": chunk.section_type,
                    "champion": chunk.champion,
                    "role": chunk.role,
                    "win": chunk.win,
                    "kda": chunk.kda,
                    "game_duration": chunk.game_duration,
                })
        
        if all_chunks:
            self.collection.add(
                documents=all_chunks,
                ids=all_ids,
                metadatas=all_metadata
            )
    
    def retrieve(
        self, 
        query: str, 
        n_results: int = 5,
        use_rerank: bool = True,
        rerank_candidates: int = 15,
        filter_metadata: Optional[Dict] = None
    ) -> List[str]:
        """
        Retrieve relevant match context with optional reranking.
        
        Args:
            query: Search query
            n_results: Number of final results to return
            use_rerank: Whether to use LLM reranking
            rerank_candidates: Number of candidates to fetch for reranking
            filter_metadata: Optional metadata filter (e.g., {"champion": "Darius"})
        """
        # Fetch more candidates if reranking
        fetch_count = rerank_candidates if use_rerank else n_results
        
        # Build where clause for filtering
        where_clause = None
        if filter_metadata:
            conditions = []
            for key, value in filter_metadata.items():
                if value is not None:
                    conditions.append({key: value})
            if len(conditions) == 1:
                where_clause = conditions[0]
            elif len(conditions) > 1:
                where_clause = {"$and": conditions}
        
        # Initial retrieval
        try:
            if where_clause:
                results = self.collection.query(
                    query_texts=[query],
                    n_results=fetch_count,
                    where=where_clause
                )
            else:
                results = self.collection.query(
                    query_texts=[query],
                    n_results=fetch_count
                )
        except Exception:
            # Fallback without filter if it fails
            results = self.collection.query(
                query_texts=[query],
                n_results=fetch_count
            )
        
        documents = results.get("documents", [[]])[0]
        
        if not documents:
            return []
        
        # Apply reranking
        if use_rerank and len(documents) > n_results:
            reranked = self.reranker.rerank(query, documents, top_k=n_results)
            return [doc for doc, score in reranked]
        
        return documents[:n_results]
    
    def retrieve_with_scores(
        self,
        query: str,
        n_results: int = 5,
        use_rerank: bool = True
    ) -> List[Tuple[str, float, Dict]]:
        """
        Retrieve with relevance scores and metadata.
        Returns: List of (document, score, metadata) tuples
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results * 3 if use_rerank else n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        
        if not documents:
            return []
        
        if use_rerank:
            reranked = self.reranker.rerank(query, documents, top_k=n_results)
            # Match back to metadata
            doc_to_meta = {doc: meta for doc, meta in zip(documents, metadatas)}
            return [
                (doc, score, doc_to_meta.get(doc, {}))
                for doc, score in reranked
            ]
        
        # Convert distances to similarity scores (ChromaDB uses L2 distance)
        results_with_scores = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            score = 1 / (1 + dist)  # Convert distance to similarity
            results_with_scores.append((doc, score, meta))
        
        return results_with_scores[:n_results]


def build_rag_context(
    matches: List[dict], 
    puuid: str, 
    query: str = "Summarize this player's recent match performance",
    use_rerank: bool = True,
    filter_champion: Optional[str] = None,
    filter_role: Optional[str] = None
) -> str:
    """
    Build RAG context from matches with semantic chunking and reranking.
    
    Args:
        matches: List of match JSONs
        puuid: Player's PUUID
        query: Search query
        use_rerank: Whether to use LLM reranking
        filter_champion: Optional champion filter
        filter_role: Optional role filter
    """
    rag = MatchRAG()
    rag.index_matches(matches, puuid)
    
    # Build filter
    filter_metadata = {}
    if filter_champion:
        filter_metadata["champion"] = filter_champion
    if filter_role:
        filter_metadata["role"] = filter_role.upper()
    
    relevant_docs = rag.retrieve(
        query, 
        n_results=5,
        use_rerank=use_rerank,
        filter_metadata=filter_metadata if filter_metadata else None
    )
    
    context = "\n\n---\n\n".join(relevant_docs)
    return context
