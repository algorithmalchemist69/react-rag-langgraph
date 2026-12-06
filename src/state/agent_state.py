from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

#state that flows through the graph
#messages holds the full ReAct trace -> HumanMessage (question), AIMessage (reasoning / tool calls / final answer)
#and ToolMessage (tool output = observation), all of them are BaseMessage
#add_messages -> new messages returned by a node get appended to the list instead of replacing it
class AgentState(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]
