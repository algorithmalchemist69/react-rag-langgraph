from pathlib import Path
from src.config.settings import DATA_DIR
from src.ingestion.loader import load_documents
from src.ingestion.splitter import split_documents
from src.vectorstore.store import add_documents,reset_vectorstore,count_chunks

def run_ingestion(data_dir:Path=DATA_DIR,urls:list[str]|None=None,reset:bool=False)->int:
    '''Full ingestion pipeline: loader -> splitter -> vectorstore

    Args:
        data_dir (Path): folder with the pdf / txt / md files
        urls (list[str]): optional web pages to load
        reset (bool): delete the old vector store before adding the new chunks

    Returns:
        int: number of chunks added
    '''
    documents=load_documents(data_dir,urls)
    if not documents:
        print(f"[WARN] Nothing to ingest, add files to {data_dir} or pass --url")
        return 0
    chunks=split_documents(documents)
    if reset:
        reset_vectorstore()
        print("[INFO] Old vector store deleted")
    add_documents(chunks)
    print(f"[INFO] Vector store now has {count_chunks()} chunks")
    return len(chunks)

if __name__=="__main__":
    run_ingestion()
