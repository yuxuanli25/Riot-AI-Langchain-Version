"""LangChain Agent for LoL match analysis."""
import json
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from .langchain_config import get_chat_model
from .lc_tools import get_all_tools, get_analysis_tools
from .lc_memory import (
    session_manager,
    create_session,
    get_session_memory,
    get_session_context,
)


SYSTEM_PROMPT = """You are an expert League of Legends match analyst and coach. 
Your goal is to help players understand and improve their gameplay by analyzing their match history.

You have access to tools that can:
1. Fetch player data and match history from the Riot API
2. Compute detailed statistics and identify patterns
3. Search through match data using semantic retrieval
4. Compare performance across champions, roles, and time periods

When analyzing a player:
1. First, fetch their match data if not already available
2. Compute relevant statistics based on the query
3. Use retrieval tools to find specific patterns or examples
4. Provide actionable insights with specific data points

Always back up your analysis with concrete statistics and examples from the matches.
Be encouraging but honest about areas for improvement.
"""


@dataclass
class AgentThought:
    """A single step in agent reasoning."""
    type: str
    content: str
    tool_name: Optional[str] = None
    tool_input: Optional[Dict] = None


class StreamingCallbackHandler(BaseCallbackHandler):
    """Callback handler for streaming agent events."""
    
    def __init__(self):
        self.events: List[Dict[str, Any]] = []
        self.current_tool: Optional[str] = None
    
    def on_llm_start(self, serialized: Dict[str, Any], prompts: List[str], **kwargs):
        pass
    
    def on_llm_new_token(self, token: str, **kwargs):
        self.events.append({
            "event": "token",
            "data": {"token": token}
        })
    
    def on_llm_end(self, response: LLMResult, **kwargs):
        pass
    
    def on_tool_start(self, serialized: Dict[str, Any], input_str: str, **kwargs):
        tool_name = serialized.get("name", "unknown")
        self.current_tool = tool_name
        self.events.append({
            "event": "tool_start",
            "data": {
                "tool": tool_name,
                "input": input_str[:500]
            }
        })
    
    def on_tool_end(self, output: str, **kwargs):
        self.events.append({
            "event": "tool_end",
            "data": {
                "tool": self.current_tool,
                "output": output[:1000] if len(output) > 1000 else output
            }
        })
        self.current_tool = None
    
    def on_tool_error(self, error: Exception, **kwargs):
        self.events.append({
            "event": "tool_error",
            "data": {
                "tool": self.current_tool,
                "error": str(error)
            }
        })
    
    def on_agent_action(self, action, **kwargs):
        self.events.append({
            "event": "thought",
            "data": {
                "thought": f"Using {action.tool}"
            }
        })
    
    def on_agent_finish(self, finish, **kwargs):
        self.events.append({
            "event": "done",
            "data": {
                "output": finish.return_values.get("output", "")
            }
        })
    
    def get_events(self) -> List[Dict[str, Any]]:
        return self.events


class LoLAnalysisAgent:
    """Main agent class for LoL analysis."""
    
    def __init__(self):
        self.llm = get_chat_model()
        self.tools = get_all_tools()
        self.analysis_tools = get_analysis_tools()
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        
        self.agent = create_openai_functions_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=self.prompt,
        )
    
    def _get_session_context_str(self, session_id: str) -> str:
        ctx = get_session_context(session_id)
        if not ctx or not ctx.player_info:
            return "No player data loaded yet."
        
        context_parts = [
            f"Player: {ctx.player_info.get('game_name')}#{ctx.player_info.get('tag_line')}",
            f"PUUID: {ctx.puuid}",
            f"Matches loaded: {len(ctx.match_ids)}",
        ]
        
        if ctx.summary_stats:
            stats = ctx.summary_stats
            context_parts.extend([
                f"Win rate: {stats.get('winrate', 0)}%",
                f"Average KDA: {stats.get('average_kda', 0)}",
            ])
        
        return "\n".join(context_parts)
    
    def _create_executor(
        self,
        session_id: str,
        use_full_tools: bool = True,
        callbacks: Optional[List[BaseCallbackHandler]] = None,
    ) -> AgentExecutor:
        memory = get_session_memory(session_id)
        tools = self.tools if use_full_tools else self.analysis_tools
        
        agent = create_openai_functions_agent(
            llm=self.llm,
            tools=tools,
            prompt=self.prompt,
        )
        
        return AgentExecutor(
            agent=agent,
            tools=tools,
            memory=memory,
            verbose=True,
            return_intermediate_steps=True,
            handle_parsing_errors=True,
            max_iterations=10,
            callbacks=callbacks,
        )
    
    def analyze(
        self,
        game_name: str,
        tag_line: str,
        query: str,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run initial analysis for a player (synchronous)."""
        if not session_id or not session_manager.session_exists(session_id):
            session_id = create_session()
        
        full_query = f"""
        Analyze player: {game_name}#{tag_line}
        
        Query: {query}
        
        Steps:
        1. First fetch the player's match data using fetch_player_matches
        2. Compute their statistics using compute_player_statistics
        3. Based on the query, use appropriate tools to gather insights
        4. Provide a comprehensive analysis with specific data points
        """
        
        callback = StreamingCallbackHandler()
        
        executor = self._create_executor(
            session_id=session_id,
            use_full_tools=True,
            callbacks=[callback],
        )
        
        try:
            result = executor.invoke({
                "input": full_query,
                "chat_history": [],
            })
            
            output = result.get("output", "")
            intermediate_steps = result.get("intermediate_steps", [])
            
            player_info = None
            match_ids = []
            summary_stats = None
            
            for step in intermediate_steps:
                action, observation = step
                if action.tool == "fetch_player_matches":
                    try:
                        data = json.loads(observation)
                        if data.get("status") == "success":
                            player_info = data.get("player")
                            match_ids = data.get("match_ids", [])
                    except:
                        pass
                elif action.tool == "compute_player_statistics":
                    try:
                        data = json.loads(observation)
                        summary_stats = data.get("summary_stats")
                    except:
                        pass
            
            if player_info:
                session_manager.set_player_data(
                    session_id=session_id,
                    player_info=player_info,
                    match_ids=match_ids,
                    summary_stats=summary_stats,
                )
            
            session_manager.add_interaction(session_id, query, output)
            
            trace = []
            for step in intermediate_steps:
                action, observation = step
                trace.append({
                    "type": "tool_call",
                    "tool": action.tool,
                    "input": str(action.tool_input)[:200],
                })
                trace.append({
                    "type": "tool_result",
                    "result": observation[:300] if isinstance(observation, str) else str(observation)[:300],
                })
            
            return {
                "session_id": session_id,
                "output": output,
                "trace": trace,
                "player_info": player_info,
                "summary_stats": summary_stats,
                "events": callback.get_events(),
            }
            
        except Exception as e:
            return {
                "session_id": session_id,
                "output": f"Error during analysis: {str(e)}",
                "trace": [{"type": "error", "message": str(e)}],
                "events": callback.get_events(),
            }
    
    def followup(
        self,
        session_id: str,
        query: str,
    ) -> Dict[str, Any]:
        """Handle a follow-up question (synchronous)."""
        if not session_manager.session_exists(session_id):
            return {
                "error": f"Session {session_id} not found",
                "session_id": session_id,
            }
        
        ctx = get_session_context(session_id)
        
        context_info = ""
        if ctx and ctx.puuid and ctx.match_ids:
            match_ids_json = json.dumps(ctx.match_ids)
            context_info = f"""
            
            Session context (use this data):
            - Player PUUID: {ctx.puuid}
            - Match IDs: {match_ids_json}
            - Player: {ctx.player_info.get('game_name')}#{ctx.player_info.get('tag_line')}
            """
        
        full_query = query + context_info
        
        callback = StreamingCallbackHandler()
        
        executor = self._create_executor(
            session_id=session_id,
            use_full_tools=False,
            callbacks=[callback],
        )
        
        history = session_manager.get_chat_history(session_id)
        chat_messages = []
        for msg in history:
            if msg["role"] == "user":
                chat_messages.append(HumanMessage(content=msg["content"]))
            else:
                chat_messages.append(AIMessage(content=msg["content"]))
        
        try:
            result = executor.invoke({
                "input": full_query,
                "chat_history": chat_messages,
            })
            
            output = result.get("output", "")
            intermediate_steps = result.get("intermediate_steps", [])
            
            session_manager.add_interaction(session_id, query, output)
            
            trace = []
            for step in intermediate_steps:
                action, observation = step
                trace.append({
                    "type": "tool_call",
                    "tool": action.tool,
                    "input": str(action.tool_input)[:200],
                })
                trace.append({
                    "type": "tool_result", 
                    "result": observation[:300] if isinstance(observation, str) else str(observation)[:300],
                })
            
            return {
                "session_id": session_id,
                "output": output,
                "trace": trace,
                "events": callback.get_events(),
            }
            
        except Exception as e:
            return {
                "session_id": session_id,
                "output": f"Error: {str(e)}",
                "trace": [{"type": "error", "message": str(e)}],
                "events": callback.get_events(),
            }


# Global agent instance
agent = LoLAnalysisAgent()


async def run_analysis(
    game_name: str,
    tag_line: str,
    query: str,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run initial analysis (async wrapper for sync method)."""
    return agent.analyze(game_name, tag_line, query, session_id)


async def run_followup(session_id: str, query: str) -> Dict[str, Any]:
    """Run follow-up query (async wrapper for sync method)."""
    return agent.followup(session_id, query)
