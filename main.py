import argparse
import uuid
from langchain_core.messages import BaseMessage,HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from src.config.settings import THREAD_ID,MAX_ITERATIONS

def extract_text(content) -> str:
    '''Gemini returns content as a list of blocks [{'type':'text','text':...,'extras':...}], keep only the text'''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts).strip()
    return str(content)

def ask(graph:CompiledStateGraph,question:str,thread_id:str=THREAD_ID,trace:bool=False)->str:
    '''Send one question through the ReAct graph and return the final answer

    Args:
        graph (CompiledStateGraph): compiled ReAct graph
        question (str): user question
        thread_id (str): conversation id for MemorySaver
        trace (bool): print every reason / act / observation message

    Returns:
        str: final answer text
    '''
    #every round is 2 steps (reason + act) so recursion_limit caps the loop at MAX_ITERATIONS rounds
    config={"configurable":{"thread_id":thread_id},"recursion_limit":2*MAX_ITERATIONS+1}
    final_message:BaseMessage|None=None
    #stream_mode="updates" -> after each node finishes we get {node_name:{"messages":[new messages]}}
    for event in graph.stream({"messages":[HumanMessage(content=question)]},config=config,stream_mode="updates"):
        for node,value in event.items():
            for m in value["messages"]:
                if trace:
                    m.pretty_print()
                final_message=m
    return extract_text(final_message.content) if final_message else ""

def chat(graph:CompiledStateGraph,trace:bool=False)->None:
    '''Interactive chat, same thread_id for the whole session so the agent remembers earlier questions'''
    thread_id=THREAD_ID
    print("ReAct RAG agent ready, type 'exit' to quit")
    while True:
        try:
            question=input("\nYou: ").strip()
        except (KeyboardInterrupt,EOFError):
            break
        if question.lower() in ["exit","quit","q"]:
            break
        if not question:
            continue
        try:
            answer=ask(graph,question,thread_id,trace)
            print(f"\nAssistant: {answer}")
        except GraphRecursionError:
            #the old thread ends with an unanswered tool call, so start a fresh conversation
            thread_id=str(uuid.uuid4())
            print(f"\nAssistant: stopped after {MAX_ITERATIONS} reason/act rounds without an answer, try rephrasing (memory cleared)")

def main():
    parser=argparse.ArgumentParser(description="ReAct RAG agent with LangGraph + Gemini")
    parser.add_argument("--ingest",action="store_true",help="load files from data/ (and --url pages) into the vector store")
    parser.add_argument("--reset",action="store_true",help="with --ingest: delete the old vector store first")
    parser.add_argument("--url",nargs="+",default=[],help="with --ingest: web pages to load")
    parser.add_argument("-q","--question",help="ask one question and exit (no question -> interactive chat)")
    parser.add_argument("--trace",action="store_true",help="print every reason / act / observation step")
    args=parser.parse_args()
    if (args.url or args.reset) and not args.ingest:
        parser.error("--url and --reset only work with --ingest")

    #imports inside main so --help works even before the packages / api key are set up
    if args.ingest:
        from src.ingestion.ingest import run_ingestion
        run_ingestion(urls=args.url,reset=args.reset)
        return

    from src.graph.builder import build_graph
    from src.vectorstore.store import count_chunks
    if count_chunks()==0:
        print("[WARN] Vector store is empty, run: python main.py --ingest")
    graph=build_graph()

    if args.question:
        try:
            print(ask(graph,args.question,trace=args.trace))
        except GraphRecursionError:
            print(f"Stopped after {MAX_ITERATIONS} reason/act rounds without an answer, try rephrasing the question")
    else:
        chat(graph,trace=args.trace)

if __name__=="__main__":
    main()
