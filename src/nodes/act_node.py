from langgraph.prebuilt import ToolNode
from src.tools.registry import get_tools

#ACT: ToolNode reads the tool_calls from the last AIMessage, runs those tools and returns the outputs as ToolMessages
#the ToolMessage is the Observation the llm reads in the next reason step
#handle_tool_errors=True -> if a tool fails the error is sent back to the llm as a ToolMessage instead of crashing the graph
act_node:ToolNode=ToolNode(get_tools(),handle_tool_errors=True)
