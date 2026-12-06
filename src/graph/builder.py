from langgraph.graph import StateGraph,START,END
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import MemorySaver
from src.state.agent_state import AgentState
from src.nodes.reason_node import reason_node
from src.nodes.act_node import act_node
from src.edges.should_continue import should_continue

def build_graph(memory:bool=True)->CompiledStateGraph:
    '''Wire state, reason node, act node and the conditional edge into the ReAct graph

        START -> reason -> (tool call?) -> act -> reason -> ... -> END

    Args:
        memory (bool): keep conversation history per thread_id with MemorySaver

    Returns:
        CompiledStateGraph: the compiled ReAct agent
    '''
    builder=StateGraph(AgentState)
    builder.add_node("reason",reason_node)
    builder.add_node("act",act_node)

    builder.add_edge(START,"reason")
    builder.add_conditional_edges(
        "reason",
        should_continue, #if tool call go to act or end
        {"act":"act",END:END}
    )
    builder.add_edge("act","reason") #observation goes back to reason -> this edge makes the ReAct loop

    #compile the graph
    #MemorySaver stores the state after every step, so the same thread_id remembers earlier questions
    checkpointer=MemorySaver() if memory else None
    graph=builder.compile(checkpointer=checkpointer)
    return graph
