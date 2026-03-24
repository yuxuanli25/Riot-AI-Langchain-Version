"""Lightweight session memory for agent conversations."""
import uuid
from typing import Dict, Optional, Any
from datetime import datetime
from dataclasses import dataclass, field


@dataclass
class Session:
    """Session data structure."""
    session_id: str
    created_at: datetime
    player_info: Dict = field(default_factory=dict)
    match_stats: list = field(default_factory=list)
    summary_stats: Dict = field(default_factory=dict)
    selected_matches: Dict = field(default_factory=dict)
    role_breakdown: Dict = field(default_factory=dict)
    champion_breakdown: Dict = field(default_factory=dict)
    previous_query: str = ""
    previous_answer: str = ""
    previous_task_type: str = ""
    raw_matches: list = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        """Convert session to dictionary."""
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "player_info": self.player_info,
            "match_stats": self.match_stats,
            "summary_stats": self.summary_stats,
            "selected_matches": self.selected_matches,
            "role_breakdown": self.role_breakdown,
            "champion_breakdown": self.champion_breakdown,
            "previous_query": self.previous_query,
            "previous_answer": self.previous_answer,
            "previous_task_type": self.previous_task_type,
        }


class SessionMemory:
    """In-memory session storage."""
    
    def __init__(self):
        self._sessions: Dict[str, Session] = {}
    
    def create_session(
        self,
        player_info: Dict = None,
        match_stats: list = None,
        summary_stats: Dict = None,
        selected_matches: Dict = None,
        role_breakdown: Dict = None,
        champion_breakdown: Dict = None,
        raw_matches: list = None,
    ) -> Session:
        """
        Create a new session with initial data.
        
        Returns:
            New Session object
        """
        session_id = str(uuid.uuid4())[:8]
        session = Session(
            session_id=session_id,
            created_at=datetime.now(),
            player_info=player_info or {},
            match_stats=match_stats or [],
            summary_stats=summary_stats or {},
            selected_matches=selected_matches or {},
            role_breakdown=role_breakdown or {},
            champion_breakdown=champion_breakdown or {},
            raw_matches=raw_matches or [],
        )
        self._sessions[session_id] = session
        return session
    
    def get_session(self, session_id: str) -> Optional[Session]:
        """
        Get a session by ID.
        
        Returns:
            Session if found, None otherwise
        """
        return self._sessions.get(session_id)
    
    def update_session(self, session_id: str, data: Dict[str, Any]) -> Optional[Session]:
        """
        Update session with new data.
        
        Args:
            session_id: Session ID
            data: Dict of fields to update
            
        Returns:
            Updated Session if found, None otherwise
        """
        session = self._sessions.get(session_id)
        if not session:
            return None
        
        for key, value in data.items():
            if hasattr(session, key):
                setattr(session, key, value)
        
        return session
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a session."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False
    
    def list_sessions(self) -> list:
        """List all session IDs."""
        return list(self._sessions.keys())
    
    def cleanup_old_sessions(self, max_age_hours: int = 24):
        """Remove sessions older than max_age_hours."""
        now = datetime.now()
        to_delete = []
        for session_id, session in self._sessions.items():
            age = (now - session.created_at).total_seconds() / 3600
            if age > max_age_hours:
                to_delete.append(session_id)
        
        for session_id in to_delete:
            del self._sessions[session_id]


session_memory = SessionMemory()


def create_session(**kwargs) -> Session:
    """Create a new session."""
    return session_memory.create_session(**kwargs)


def get_session(session_id: str) -> Optional[Session]:
    """Get a session by ID."""
    return session_memory.get_session(session_id)


def update_session(session_id: str, data: Dict[str, Any]) -> Optional[Session]:
    """Update a session."""
    return session_memory.update_session(session_id, data)
