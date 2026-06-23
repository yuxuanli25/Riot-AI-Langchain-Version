"""LangChain memory management for conversation sessions."""
import uuid
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, field
from datetime import datetime

from langchain.memory import ConversationBufferMemory, ConversationSummaryBufferMemory
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


@dataclass
class SessionContext:
    """Extended context for a player analysis session."""
    player_info: Optional[Dict[str, str]] = None
    match_ids: List[str] = field(default_factory=list)
    puuid: Optional[str] = None
    summary_stats: Optional[Dict] = None
    match_stats: List[Dict] = field(default_factory=list)
    last_query: Optional[str] = None
    last_response: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)


class SessionMemoryManager:
    """Manages LangChain memory instances for multiple sessions."""
    
    def __init__(self):
        self._memories: Dict[str, ConversationBufferMemory] = {}
        self._contexts: Dict[str, SessionContext] = {}
    
    def create_session(self) -> str:
        """Create a new session with fresh memory."""
        session_id = str(uuid.uuid4())
        self._memories[session_id] = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="output",
        )
        self._contexts[session_id] = SessionContext()
        return session_id
    
    def get_memory(self, session_id: str) -> Optional[ConversationBufferMemory]:
        """Get memory for a session."""
        return self._memories.get(session_id)
    
    def get_context(self, session_id: str) -> Optional[SessionContext]:
        """Get extended context for a session."""
        return self._contexts.get(session_id)
    
    def set_player_data(
        self,
        session_id: str,
        player_info: Dict[str, str],
        match_ids: List[str],
        summary_stats: Optional[Dict] = None,
        match_stats: Optional[List[Dict]] = None,
    ):
        """Store player data in session context."""
        ctx = self._contexts.get(session_id)
        if ctx:
            ctx.player_info = player_info
            ctx.match_ids = match_ids
            ctx.puuid = player_info.get("puuid")
            ctx.summary_stats = summary_stats
            ctx.match_stats = match_stats or []
    
    def add_interaction(
        self,
        session_id: str,
        human_message: str,
        ai_message: str,
    ):
        """Add a human-AI interaction to memory."""
        memory = self._memories.get(session_id)
        ctx = self._contexts.get(session_id)
        
        if memory:
            memory.chat_memory.add_user_message(human_message)
            memory.chat_memory.add_ai_message(ai_message)
        
        if ctx:
            ctx.last_query = human_message
            ctx.last_response = ai_message
    
    def get_chat_history(self, session_id: str) -> List[Dict[str, str]]:
        """Get formatted chat history for a session."""
        memory = self._memories.get(session_id)
        if not memory:
            return []
        
        messages = memory.chat_memory.messages
        history = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                history.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                history.append({"role": "assistant", "content": msg.content})
        return history
    
    def get_memory_variables(self, session_id: str) -> Dict[str, Any]:
        """Get memory variables for agent."""
        memory = self._memories.get(session_id)
        if not memory:
            return {"chat_history": []}
        return memory.load_memory_variables({})
    
    def clear_session(self, session_id: str):
        """Clear a session's memory and context."""
        if session_id in self._memories:
            self._memories[session_id].clear()
            del self._memories[session_id]
        if session_id in self._contexts:
            del self._contexts[session_id]
    
    def session_exists(self, session_id: str) -> bool:
        """Check if a session exists."""
        return session_id in self._memories
    
    def get_all_sessions(self) -> List[str]:
        """Get all active session IDs."""
        return list(self._memories.keys())
    
    def get_session_summary(self, session_id: str) -> Optional[Dict]:
        """Get a summary of the session state."""
        ctx = self._contexts.get(session_id)
        if not ctx:
            return None
        
        memory = self._memories.get(session_id)
        message_count = len(memory.chat_memory.messages) if memory else 0
        
        return {
            "session_id": session_id,
            "player": ctx.player_info,
            "match_count": len(ctx.match_ids),
            "message_count": message_count,
            "created_at": ctx.created_at.isoformat(),
            "last_query": ctx.last_query,
        }


# Global session manager instance
session_manager = SessionMemoryManager()


def create_session() -> str:
    """Create a new session."""
    return session_manager.create_session()


def get_session_memory(session_id: str) -> Optional[ConversationBufferMemory]:
    """Get memory for a session."""
    return session_manager.get_memory(session_id)


def get_session_context(session_id: str) -> Optional[SessionContext]:
    """Get context for a session."""
    return session_manager.get_context(session_id)
