import os

from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

from src.config import get_settings


_configured = False


def configure_llamaindex() -> None:
    global _configured

    if _configured:
        return

    settings = get_settings()

    if not settings.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing. Add it inside your .env file.")


    #This disables HuggingFace tokenizer parallel warning.
    #Sometimes HuggingFace shows unnecessary warning messages. This line reduces those warnings.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    

    Settings.embed_model = HuggingFaceEmbedding(
        model_name=settings.EMBED_MODEL_NAME,
        cache_folder=settings.EMBED_CACHE_DIR,
    )

    Settings.llm = Groq(
        model=settings.GROQ_MODEL,
        api_key=settings.GROQ_API_KEY,
        temperature=0.8,
        max_tokens=settings.MAX_OUTPUT_TOKENS,
    )

    Settings.chunk_size = settings.CHUNK_SIZE
    Settings.chunk_overlap = settings.CHUNK_OVERLAP

    _configured = True

