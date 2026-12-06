from functools import lru_cache
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from src.config.settings import TOP_K
from src.vectorstore.store import get_vectorstore

@lru_cache
def get_retriever()->VectorStoreRetriever:
    '''Turn the vector store into a retriever that returns the TOP_K most similar chunks'''
    return get_vectorstore().as_retriever(search_type="similarity",search_kwargs={"k":TOP_K})

def retrieve_documents(query:str)->list[Document]:
    '''Similarity search -> embed the query and return the chunks closest to it

    Args:
        query (str): search query

    Returns:
        list[Document]: most relevant Documents
    '''
    return get_retriever().invoke(query)

if __name__=="__main__":
    for doc in retrieve_documents("What is the ReAct pattern?"):
        print(doc.metadata.get("source_file"),"->",doc.page_content[:150],"\n")
