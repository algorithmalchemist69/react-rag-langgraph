from functools import lru_cache
from langchain_core.messages import AIMessage
from src.config.llm import get_llm
from src.config.prompts import REACT_PROMPT
from src.state.agent_state import AgentState
from src.tools.registry import get_tools

@lru_cache
def get_reason_chain():
    '''prompt | llm with tools
    bind_tools sends the tool schemas to gemini with every call so it knows which tools it can use'''
    llm_with_tools=get_llm().bind_tools(get_tools())
    return REACT_PROMPT|llm_with_tools

def reason_node(state:AgentState)->dict[str,list[AIMessage]]:
    '''REASON: the llm reads the conversation + all previous observations and decides to either
    call a tool (AIMessage with tool_calls) or give the final answer (AIMessage with no tool_calls)'''
    #the template adds the system prompt on every call but it is not saved in the state, so memory does not fill up with copies of it
    response:AIMessage=get_reason_chain().invoke({"messages":state["messages"]})
    return {"messages":[response]}
