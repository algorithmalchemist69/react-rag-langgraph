from langchain_core.documents import Document
from langchain_core.tools import tool
from pydantic import BaseModel,Field
from src.vectorstore.retriever import retrieve_documents

#input schema of the tool -> gemini reads the Field description to know what to put in query
class RetrieveContextInput(BaseModel):
    query:str=Field(description="short focused search query (key terms, not the whole question), for example 'scaled dot product attention'")

def format_docs(docs:list[Document])->str:
    '''Join the retrieved chunks into one string, each chunk has its source (and page for pdfs) on top'''
    parts=[]
    for i,doc in enumerate(docs,start=1):
        source=doc.metadata.get("source_file") or doc.metadata.get("source","unknown")
        page=doc.metadata.get("page")
        if isinstance(page,int):
            source=f"{source} (page {page+1})" #pypdf pages start from 0
        parts.append(f"[{i}] Source: {source}\n{doc.page_content}")
    return "\n\n".join(parts)

#@tool turns the function into a tool, the llm sees the name + docstring (what it does) + args_schema (its inputs)
@tool(args_schema=RetrieveContextInput)
def retrieve_context(query:str)->str:
    '''Search the knowledge base and return the chunks most relevant to the query, each with its source.
    Use this whenever the question needs facts from the documents.'''
    docs=retrieve_documents(query)
    if not docs:
        return "No relevant documents found in the knowledge base."
    return format_docs(docs)
