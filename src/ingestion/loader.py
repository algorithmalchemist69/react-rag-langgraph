import os
from pathlib import Path
#WebBaseLoader warns if no user agent is set, it checks this when imported so set it before the import
os.environ.setdefault("USER_AGENT","react-rag-langgraph")
from langchain_community.document_loaders import PyPDFLoader,TextLoader,WebBaseLoader
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

def load_files(files:list[Path],loader_cls:type[BaseLoader],file_type:str,**loader_kwargs)->list[Document]:
    '''Load a list of files with the given langchain loader and tag every Document with its source

    Args:
        files (list[Path]): paths of the files to load
        loader_cls (type[BaseLoader]): langchain document loader class (PyPDFLoader, TextLoader ...)
        file_type (str): pdf / text, saved in the metadata

    Returns:
        list[Document]: langchain Documents
    '''
    documents=[]
    for file in files:
        try:
            docs=loader_cls(str(file),**loader_kwargs).load()
            for doc in docs:
                doc.metadata["source_file"]=file.name
                doc.metadata["file_type"]=file_type
            documents.extend(docs)
            print(f"  loaded {len(docs)} docs from {file.name}")
        except Exception as e:
            print(f"  [ERROR] could not load {file.name}: {e}")
    return documents

def load_pdfs(data_dir:Path)->list[Document]:
    '''Load every pdf inside data_dir (PyPDFLoader gives one Document per page)'''
    pdf_files=list(Path(data_dir).glob("**/*.pdf"))
    print(f"[INFO] Found {len(pdf_files)} PDF files")
    return load_files(pdf_files,PyPDFLoader,"pdf")

def load_text_files(data_dir:Path)->list[Document]:
    '''Load every .txt and .md file inside data_dir'''
    text_files=list(Path(data_dir).glob("**/*.txt"))+list(Path(data_dir).glob("**/*.md"))
    print(f"[INFO] Found {len(text_files)} text files")
    return load_files(text_files,TextLoader,"text",autodetect_encoding=True)

def load_web_pages(urls:list[str])->list[Document]:
    '''Load web pages, WebBaseLoader downloads the html and keeps only the text'''
    if not urls:
        return []
    print(f"[INFO] Loading {len(urls)} web pages")
    documents=[]
    for url in urls:
        try:
            docs=WebBaseLoader(web_paths=[url]).load()
            for doc in docs:
                doc.metadata["source_file"]=url
                doc.metadata["file_type"]="web"
            documents.extend(docs)
            print(f"  loaded {url}")
        except Exception as e:
            print(f"  [ERROR] could not load {url}: {e}")
    return documents

def load_documents(data_dir:Path,urls:list[str]|None=None)->list[Document]:
    '''Load pdfs + text files from data_dir and any web pages given in urls'''
    data_dir=Path(data_dir)
    print(f"[INFO] Data path: {data_dir}")
    documents=[]
    if data_dir.exists():
        documents.extend(load_pdfs(data_dir))
        documents.extend(load_text_files(data_dir))
    else:
        print(f"[WARN] {data_dir} does not exist")
    documents.extend(load_web_pages(urls or []))
    print(f"[INFO] Total loaded documents: {len(documents)}")
    return documents

if __name__=="__main__":
    from src.config.settings import DATA_DIR
    docs=load_documents(DATA_DIR)
    print("Example document:",docs[0] if docs else None)
