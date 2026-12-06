# ReAct RAG with LangGraph

ReAct agent (Reason -> Act -> Observe loop) that answers questions from your own documents.

- chat model: Google Gemini
- embeddings: free Hugging Face model running locally (`Qwen/Qwen3-Embedding-0.6B`, on the Apple GPU via mps)
- vector store: Chroma (default) or FAISS

```
START -> reason -> (tool call?) --yes--> act -> reason -> ...
                         |
                         no --> END
```

## Setup

```bash
uv sync                      # or: pip install -r requirements.txt
cp .env.example .env         # then put your GOOGLE_API_KEY in .env
```

`.env` keys:

| key | what |
|---|---|
| `GOOGLE_API_KEY` | Gemini API key (only the chat model needs it) |
| `MODEL` | chat model, default `gemini-3.5-flash-lite` |
| `HF_EMBEDDING_MODEL` | optional, default `Qwen/Qwen3-Embedding-0.6B` |
| `EMBEDDING_DEVICE` | optional, `mps` / `cuda` / `cpu`, auto picked if not set |
| `VECTOR_STORE` | optional, `chroma` (default) or `faiss` |

The first ingest downloads the embedding model (~1.2GB) to `~/.cache/huggingface`. After that it runs offline.

## Run

```bash
# 1. ingest: put pdf / txt / md files in data/ then
uv run main.py --ingest
uv run main.py --ingest --url https://example.com/page   # also load web pages
uv run main.py --ingest --reset                          # wipe and rebuild (needed after changing HF_EMBEDDING_MODEL)

# 2. ask
uv run main.py -q "What is the ReAct pattern?"
uv run main.py -q "How is agentic RAG different from normal RAG?" --trace   # shows every reason/act/observation

# 3. chat (remembers earlier questions)
uv run main.py
```

## Where things are

| step | file |
|---|---|
| settings (models, chunk size, top k, vector store, max loop rounds) | `src/config/settings.py` |
| Gemini chat model + Hugging Face embeddings + device pick | `src/config/llm.py` |
| ReAct system prompt | `src/config/prompts.py` |
| load -> split -> store | `src/ingestion/` |
| Chroma / FAISS store + retriever | `src/vectorstore/` |
| retriever wrapped as a tool | `src/tools/rag_tool.py` (add more tools in `registry.py`) |
| REASON node | `src/nodes/reason_node.py` |
| ACT node (ToolNode) | `src/nodes/act_node.py` |
| LOOP edge | `src/edges/should_continue.py` |
| graph wiring + MemorySaver | `src/graph/builder.py` |
