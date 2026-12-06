from langchain_core.tools import BaseTool
from src.tools.rag_tool import retrieve_context

def get_tools()->list[BaseTool]:
    '''All the tools the agent can use, these get bound to the llm (reason node) and given to the ToolNode (act node)
    to add a new tool -> write it with @tool and add it to this list'''
    return [retrieve_context]
