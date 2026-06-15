from typing import Dict, List, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from src.ingest import ingest_directory
from src.logging_config import setup_logging
from src.query import ask_question, clear_query_cache, retrieve_only

setup_logging()

app = FastAPI(
    title="LlamaIndex + Qdrant RAG API",
    description="Document-only RAG API using LlamaIndex, Qdrant, and Groq.",
    version="1.0.0",
)


class ChatMessage(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: str
    chat_history: Optional[List[ChatMessage]] = None


class RetrieveRequest(BaseModel):
    question: str


class IngestRequest(BaseModel):
    data_dir: Optional[str] = None
    reset: bool = False


@app.get("/health")
def health():
    return {
        "status": "ok",
    }


@app.post("/ingest")
def ingest(request: IngestRequest):
    result = ingest_directory(
        data_dir=request.data_dir,
        reset=request.reset,
    )

    clear_query_cache()
    return result


@app.post("/ask")
def ask(request: AskRequest):
    chat_history: Optional[List[Dict[str, str]]] = None

    if request.chat_history:
        chat_history = [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in request.chat_history
        ]

    return ask_question(
        question=request.question,
        chat_history=chat_history,
    )


@app.post("/retrieve")
def retrieve(request: RetrieveRequest):
    return retrieve_only(
        question=request.question,
    )