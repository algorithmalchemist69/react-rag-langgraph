import hashlib
import shutil
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from src.config.llm import get_embeddings
from src.config.settings import VECTOR_STORE,CHROMA_DIR,FAISS_DIR,COLLECTION_NAME

### Chroma ###
def get_chroma()->Chroma:
    '''Open the chroma collection saved in CHROMA_DIR (creates it if it does not exist)
    persist_directory -> vectors are saved on disk so we ingest once and query many times'''
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        client_settings=Settings(anonymized_telemetry=False) #chroma sends anonymous usage data by default, switch it off
    )

### FAISS ###
def load_faiss()->FAISS|None:
    '''Load the faiss index saved in FAISS_DIR, None if it was not built yet'''
    if not (FAISS_DIR/"index.faiss").exists():
        return None
    #faiss saves the documents with pickle, allow_dangerous_deserialization is fine here because we created the file
    return FAISS.load_local(str(FAISS_DIR),get_embeddings(),allow_dangerous_deserialization=True)

def get_vectorstore()->VectorStore:
    '''Vector store picked in settings.VECTOR_STORE -> chroma or faiss'''
    if VECTOR_STORE=="faiss":
        vectorstore=load_faiss()
        if vectorstore is None:
            raise FileNotFoundError("FAISS index not found, run: python main.py --ingest")
        return vectorstore
    return get_chroma()

def make_chunk_id(chunk:Document)->str:
    '''Same chunk -> same id, so running ingest again does not add duplicates'''
    key=f"{chunk.metadata.get('source')}-{chunk.metadata.get('page',0)}-{chunk.metadata.get('start_index',0)}"
    return hashlib.md5(key.encode()).hexdigest()

def add_documents(chunks:list[Document])->VectorStore:
    '''Embed the chunks with the hugging face model and store them in the vector store

    Args:
        chunks (list[Document]): chunked Documents from the splitter

    Returns:
        VectorStore: the vector store (Chroma or FAISS)
    '''
    chunks=filter_complex_metadata(chunks) #only str/int/float/bool values are allowed in metadata
    ids=[make_chunk_id(chunk) for chunk in chunks]
    print(f"[INFO] Embedding and storing {len(chunks)} chunks in {VECTOR_STORE}...")
    if VECTOR_STORE=="faiss":
        vectorstore=load_faiss()
        if vectorstore is None:
            vectorstore=FAISS.from_documents(chunks,get_embeddings(),ids=ids)
        else:
            #faiss errors on ids that already exist, so only add the new chunks
            existing=set(vectorstore.index_to_docstore_id.values())
            new=[(chunk,id) for chunk,id in zip(chunks,ids) if id not in existing]
            if new:
                vectorstore.add_documents([chunk for chunk,_ in new],ids=[id for _,id in new])
        vectorstore.save_local(str(FAISS_DIR))
        print(f"[INFO] Saved vectors to {FAISS_DIR}")
    else:
        vectorstore=get_chroma()
        vectorstore.add_documents(chunks,ids=ids) #chroma upserts -> same id overwrites the old chunk
        print(f"[INFO] Saved vectors to {CHROMA_DIR}")
    return vectorstore

def count_chunks()->int:
    '''Number of chunks currently in the vector store'''
    if VECTOR_STORE=="faiss":
        vectorstore=load_faiss()
        return vectorstore.index.ntotal if vectorstore else 0
    return get_chroma()._collection.count()

def reset_vectorstore()->None:
    '''Delete all stored vectors (do this when you change the data or the embedding model)'''
    if VECTOR_STORE=="faiss":
        shutil.rmtree(FAISS_DIR,ignore_errors=True)
    else:
        get_chroma().delete_collection()
