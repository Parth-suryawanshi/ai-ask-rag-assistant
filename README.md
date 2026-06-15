# LlamaIndex + Qdrant RAG

A production-level document-only RAG (Retrieval-Augmented Generation) chatbot built with LlamaIndex, Qdrant, and Groq.

## Features

- **Document-only retrieval**: Answers questions only from uploaded documents
- **Three intent modes**: Small talk, RAG answers, and out-of-scope fallback
- **Privacy-focused**: No source metadata or file provenance exposed to users
- **Duplicate handling**: Automatic cleanup of duplicate embeddings on re-ingestion
- **Multi-interface**: CLI and FastAPI endpoints
- **Follow-up support**: Question rewriting for context-aware follow-ups
- **Relevance checking**: Optional semantic relevance validation

## Setup

### Prerequisites

- Python 3.9+
- Qdrant vector database (local or cloud)
- Groq API key (for LLM)

### Installation

1. Clone or navigate to the repository:
   ```bash
   cd d:\Artificial_Intelligence\Llamaindex_qdrant_rag
   ```

2. Create and activate a Python virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the root directory with your configuration:
   ```env
   # Groq LLM
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=llama-3.1-8b-instant

   # Qdrant
   QDRANT_URL=http://localhost:6333
   QDRANT_API_KEY=your_qdrant_key_if_cloud_hosted
   QDRANT_COLLECTION_NAME=llamaindex_rag_docs

   # Embeddings
   EMBED_MODEL_NAME=BAAI/bge-small-en-v1.5
   EMBED_CACHE_DIR=.cache/embeddings

   # RAG settings
   DATA_DIR=data
   CHUNK_SIZE=768
   CHUNK_OVERLAP=100
   SIMILARITY_TOP_K=4
   SIMILARITY_CUTOFF=0.35
   ```


```

**Cloud:**
Set `QDRANT_URL` and `QDRANT_API_KEY` in `.env` to your Qdrant Cloud cluster URL and API key.

## Usage

### CLI

#### 1. Ingest documents

```bash
python main.py ingest --data-dir data
```

To reset and re-create the collection (clears all old embeddings):
```bash
python main.py ingest --data-dir data --reset
```

#### 2. Ask a question

```bash
python main.py ask "What is the main topic of the documents?"
```

#### 3. Retrieve only (test retrieval speed)

```bash
python main.py retrieve "Your question here"
```

### FastAPI

Start the API server:
```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

#### Health check
```bash
curl http://localhost:8000/health
```

#### Ingest documents
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"data_dir": "data", "reset": false}'
```

#### Ask a question
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main topic?",
    "chat_history": [
      {"role": "user", "content": "Hello"},
      {"role": "assistant", "content": "Hi there!"}
    ]
  }'
```

#### Retrieve only
```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"question": "Your question here"}'
```

## Architecture

### Core Modules

- **`src/query.py`** - Main RAG query engine with intent classification, retrieval, and answer synthesis
- **`src/ingest.py`** - Document ingestion pipeline with chunking and embedding
- **`src/qdrant_store.py`** - Qdrant client management and collection setup
- **`src/llama_config.py`** - LLM and embedding model configuration
- **`src/greeter.py`** - Small talk and out-of-scope fallback responses
- **`src/config.py`** - Centralized settings management
- **`main.py`** - CLI entrypoint
- **`api.py`** - FastAPI entrypoint

### Query Flow

1. **Intent Classification** - LLM determines if query is small talk, RAG question, or out-of-scope
2. **Question Rewriting** - Follow-up questions are rewritten using chat history for clarity
3. **Retrieval** - Top-k relevant chunks are fetched from Qdrant
4. **Similarity Filtering** - Low-relevance chunks are filtered out
5. **Relevance Check** (optional) - LLM validates if retrieved context answers the question
6. **Answer Generation** - LLM synthesizes an answer from the retrieved context
7. **Response** - Answer returned with timing info; sources always empty for privacy

### Duplicate Handling

When you re-ingest the same document:
1. Each document is assigned a hidden `_doc_id` (SHA256 hash of resolved file path)
2. Before ingesting new chunks, old points with the same `_doc_id` are deleted from Qdrant
3. New chunks are then ingested and embedded

This ensures no duplicate embeddings accumulate without relying on visible file-name metadata.

### Privacy

- **No source metadata returned**: `sources` field is always empty in API responses
- **No file names stored**: `file_name`, `file_path`, and `source` are not added to Qdrant payloads
- **Internal tracking only**: Hidden `_doc_id` is used only for duplicate cleanup
- **CLI suppression**: CLI prints "SOURCES: (suppressed)" placeholder

## Configuration

All settings are read from `.env` or can be passed via environment variables. See [src/config.py](src/config.py) for all available options:

- `GROQ_API_KEY` - Your Groq API key
- `GROQ_MODEL` - LLM model name (default: llama-3.1-8b-instant)
- `QDRANT_URL` - Qdrant server URL
- `QDRANT_API_KEY` - Qdrant API key (if cloud-hosted)
- `EMBED_MODEL_NAME` - HuggingFace embedding model
- `CHUNK_SIZE` - Document chunk size in tokens
- `SIMILARITY_TOP_K` - Number of top chunks to retrieve
- `ENABLE_RELEVANCE_CHECK` - Enable optional LLM relevance validation

## Data Directory Structure

Place your documents in the `data/` directory (or custom path via `DATA_DIR`):

```
data/
  ├── document1.pdf
  ├── document2.txt
  └── subfolder/
      └── document3.md
```

Supported formats: PDF, DOCX, TXT, MD, CSV, HTML, HTM

## Logging

Logs are written to `logs/rag_app.log` by default. Check logs for:
- Ingestion progress and document counts
- Query timings (retrieval + synthesis)
- Any errors during retrieval or answer generation

## Troubleshooting

### Qdrant connection error
- Verify Qdrant is running: `curl http://localhost:6333/health`
- Check `QDRANT_URL` in `.env`

### Groq API error
- Verify `GROQ_API_KEY` is set and valid
- Check your Groq API quota

### No documents found on ingest
- Ensure documents are in the `DATA_DIR` folder
- Check file extensions are in: `.pdf`, `.docx`, `.txt`, `.md`, `.csv`, `.html`, `.htm`

### Slow retrieval
- Increase `SIMILARITY_TOP_K` if too few results
- Lower `CHUNK_SIZE` for more granular search
- Ensure Qdrant is not under resource constraints

## Performance Notes

- First ingest will take time as HuggingFace embeddings are downloaded and cached
- Subsequent ingests are faster
- Retrieval is typically <2s with default settings
- Answer synthesis (LLM) typically adds 2-5s depending on Groq availability

## License

Internal use only.
