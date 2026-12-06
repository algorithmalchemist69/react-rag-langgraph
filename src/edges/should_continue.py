from typing import Literal
from langgraph.graph import END
from langgraph.prebuilt import tools_condition
from src.state.agent_state import AgentState

def should_continue(state:AgentState)->Literal["act","__end__"]:
    '''LOOP: decides where to go after the reason node
    tools_condition returns "tools" if the last AIMessage has tool_calls, else "__end__"
    our act node is called "act" so "tools" -> "act"'''
    if tools_condition(state)=="tools":
        return "act"
    return END
