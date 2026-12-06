import os
from functools import lru_cache
import torch
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer
from src.config.settings import GOOGLE_API_KEY,MODEL,HF_EMBEDDING_MODEL,EMBEDDING_DEVICE

def check_api_key():
    '''Make sure the google api key is loaded from .env before creating the chat model'''
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not found, add it to react_rag_langgraph/.env")
    os.environ["GOOGLE_API_KEY"]=GOOGLE_API_KEY

def get_device()->str:
    '''Pick the fastest device on this pc for the embedding model
    mps -> apple silicon gpu, cuda -> nvidia gpu, else cpu'''
    if EMBEDDING_DEVICE:
        return EMBEDDING_DEVICE
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

#lru_cache -> the model is created only the first time the function is called, after that the same object is returned
@lru_cache
def get_llm()->ChatGoogleGenerativeAI:
    '''Gemini chat model used in the reason node'''
    check_api_key()
    return ChatGoogleGenerativeAI(model=MODEL,api_key=GOOGLE_API_KEY)

@lru_cache
def get_embeddings()->HuggingFaceEmbeddings:
    '''Free hugging face embedding model that runs locally (sentence-transformers)
    first run downloads the model to ~/.cache/huggingface, after that it works offline'''
    device=get_device()
    base_kwargs={"normalize_embeddings":True} #unit length vectors -> distance search ranks the same as cosine similarity
    embeddings=HuggingFaceEmbeddings(
        model_name=HF_EMBEDDING_MODEL,
        model_kwargs={"device":device},
        encode_kwargs=base_kwargs
    )
    #some models (Qwen3, EmbeddingGemma ...) expect an instruction prompt in front of queries / documents
    #only use the prompts the model actually has, models without them (bge, MiniLM) crash if prompt_name is passed
    client:SentenceTransformer=embeddings._client #the sentence-transformers model inside the langchain wrapper
    prompts=client.prompts
    if "document" in prompts:
        embeddings.encode_kwargs={**base_kwargs,"prompt_name":"document"}
    if "query" in prompts:
        embeddings.query_encode_kwargs={**base_kwargs,"prompt_name":"query"}
    print(f"[INFO] Loaded embedding model {HF_EMBEDDING_MODEL} on {device}")
    return embeddings
