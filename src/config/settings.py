import os
from pathlib import Path
from dotenv import load_dotenv

#project root -> react_rag_langgraph/ (settings.py is at src/config/settings.py so go 2 folders up)
BASE_DIR=Path(__file__).resolve().parents[2]

#load_dotenv reads the .env file and adds every KEY=VALUE pair to os.environ
load_dotenv(BASE_DIR/".env",override=True)

#chat model -> google gemini
GOOGLE_API_KEY=os.getenv("GOOGLE_API_KEY")
MODEL=os.getenv("MODEL","gemini-3.5-flash-lite")

#embedding model -> free hugging face model that runs locally with sentence-transformers (no api key, no cost)
#Qwen3-Embedding-0.6B: 600M params, 1024 dim vectors, top retrieval quality for its size, ~1.2GB download,
#needs ~2-3GB ram so it runs easily on the M4 Pro (24GB) gpu through mps
#lighter option for a weak pc: BAAI/bge-small-en-v1.5 (33M params, 384 dim)
HF_EMBEDDING_MODEL=os.getenv("HF_EMBEDDING_MODEL","Qwen/Qwen3-Embedding-0.6B")
EMBEDDING_DEVICE=os.getenv("EMBEDDING_DEVICE") #not set -> auto pick mps (apple gpu) / cuda (nvidia gpu) / cpu

#vector store -> "chroma" or "faiss"
VECTOR_STORE=os.getenv("VECTOR_STORE","chroma").lower()

#data folder (put pdf / txt / md files here) and the folders where the vectors are saved
DATA_DIR=BASE_DIR/"data"
CHROMA_DIR=BASE_DIR/"chroma_db"
FAISS_DIR=BASE_DIR/"faiss_store"
COLLECTION_NAME="react_rag"

#chunking -> each chunk is ~1000 characters and the next chunk repeats the last 200 so context is not cut in half
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

#retrieval -> how many chunks the rag tool returns for one search
TOP_K=4

#agent loop -> max number of reason->act rounds before the graph is stopped (avoids infinite tool loops)
MAX_ITERATIONS=8
THREAD_ID="1" #thread_id for MemorySaver, same id = same conversation
