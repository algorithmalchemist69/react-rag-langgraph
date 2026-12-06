from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config.settings import CHUNK_SIZE,CHUNK_OVERLAP

def split_documents(documents:list[Document],chunk_size:int=CHUNK_SIZE,chunk_overlap:int=CHUNK_OVERLAP)->list[Document]:
    '''Split documents into smaller chunks so each chunk fits nicely in the llm context

    Args:
        documents (list[Document]): langchain Documents from the loader
        chunk_size (int): max characters in one chunk
        chunk_overlap (int): characters repeated between two chunks

    Returns:
        list[Document]: chunked Documents (metadata is copied from the parent document)
    '''
    #tries to split on paragraphs first, then lines, then words, then characters
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n","\n"," ",""],
        add_start_index=True #saves where the chunk starts in the original doc, used to build a unique chunk id
    )
    chunks=splitter.split_documents(documents)
    print(f"[INFO] Split {len(documents)} documents into {len(chunks)} chunks")
    if chunks:
        print(f"[INFO] Example chunk: {chunks[0].page_content[:200]}...")
    return chunks
