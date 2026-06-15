"""
Production-Level Query Engine

Document-only RAG chatbot with 3 intent modes:

1. SMALL_TALK
   - greetings, thanks, bye, name-related casual conversation
   - assistant capability questions like "who are you" and "what can you do"

2. RAG_ANSWER
   - document-based question answering only
   - retrieves relevant chunks from Qdrant and answers only from uploaded-document context

3. OUT_OF_SCOPE
   - clearly outside uploaded documents
   - current facts, politics, geography, news, sports, finance, health, legal, weather, or public-information questions
   - LLM gives a short natural fallback but must not answer the actual question

Important:
- Small talk is handled by src.greeter using a strict prompt.
- Out-of-scope fallback is handled by src.greeter using a strict prompt.
- Document questions are answered only from retrieved Qdrant context.
- No general knowledge fallback is allowed.
- Streamlit/FastAPI-compatible response keys are included.
"""

import logging
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional

from llama_index.core import Settings, VectorStoreIndex, get_response_synthesizer
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.prompts import PromptTemplate
from llama_index.core.schema import QueryBundle

from src.config import get_settings
from src.greeter import answer_out_of_scope, answer_small_talk
from src.llama_config import configure_llamaindex
from src.qdrant_store import get_vector_store

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# INTENT CLASSIFICATION PROMPT
# ─────────────────────────────────────────────────────────────

INTENT_CLASSIFICATION_PROMPT = """
You are an intent classifier for an AI Ask assistant.

Classify the user message into exactly one intent:

SMALL_TALK
- Greetings: hi, hello, hey, good morning
- Thanks: thanks, thank you
- Farewells: bye, goodbye
- Simple casual chat: how are you, what's up
- Assistant identity/capability questions: who are you, what can you do, how can you help
- Short acknowledgements or closing replies: ok, okay, got it, sure, cool, yes, no, thanks, thank you, ok thanks, ok thank you 
- If the latest user message is only an acknowledgement, confirmation, or thanks, always classify it as SMALL_TALK even if chat history contains a document topic.

RAG_ANSWER
- Questions about uploaded documents
- Questions that may be answered from uploaded documents
- workflows, explanations, comparisons, tables, lists
- Follow-up questions about previous document answers
- Ambiguous informational questions where retrieval may help
- General conceptual questions where the assistant can help after checking documents

OUT_OF_SCOPE
- Unsafe or disallowed requests
- Requests for private/confidential data not present in uploaded documents
- Medical, legal, or financial advice that needs a professional
- Current/latest facts, news, weather, sports, politics, public figures, live prices
- Anything clearly unrelated where answering would require live/current information or risky advice

Rules:
1. Return exactly one label:
   SMALL_TALK
   RAG_ANSWER
   OUT_OF_SCOPE
2. Do not explain.
3. Do not add punctuation.
4. If unsure, return RAG_ANSWER.

Chat history:
{chat_history}

User message:
{question}

Intent:
"""


# ─────────────────────────────────────────────────────────────
# QUESTION REWRITE PROMPT
# ─────────────────────────────────────────────────────────────

QUESTION_REWRITE_PROMPT = """
You are a question rewriting assistant for an AI Ask system.

Your job:
Rewrite the latest user message into a clear standalone question using chat history only when needed.

When to rewrite:
- The user uses references like it, this, that, they, them, above, same, previous.
- The user asks a follow-up like:
  explain it
  give workflow
  tell me more
  in detail
  summarize this
  compare them
  list steps
- The latest message depends on previous chat context.

When not to rewrite:
- The question is already clear and standalone.
- The user is greeting, thanking, saying bye, or doing small talk.
- The user asks a completely new topic.

Rules:
1. Do not answer the question.
2. Do not add new facts.
3. Do not use outside knowledge.
4. Preserve the user’s intent and requested format.
5. Preserve wording like short answer, in detail, step by step, workflow, table, bullet points.
6. If the message is already standalone, return it unchanged.
7. Return only the rewritten question.
8. Do not add labels like "Rewritten question:".
9. Do not mention chat history.
10. Keep it concise.


Examples:

Chat history:
user: what is node?
assistant: A node is a workflow step.
Latest question:
give me its workflow
Standalone question:
Give me the workflow of a node.

Chat history:
user: explain software interfaces
assistant: Software interfaces connect system components.
Latest question:
explain it in detail
Standalone question:
Explain software interfaces in detail.

Chat history:
user: what is acknowledgement?
assistant: An acknowledgement thanks people or organizations.
Latest question:
give in short
Standalone question:
Give a short answer about acknowledgement.

Chat history:
{chat_history}

Latest question:
{question}

Standalone question:
"""


# ─────────────────────────────────────────────────────────────
# DOCUMENT-ONLY RAG SYNTHESIS PROMPT
# ─────────────────────────────────────────────────────────────


DOCUMENT_ONLY_QA_PROMPT = PromptTemplate(
    """
You are an AI Ask assistant.

Your goal is to give a useful, satisfying answer while staying grounded in the provided context and conversation.

Use chat history to:
- understand follow-up questions
- remember details the user gave during this chat, such as their name
- keep continuity with the previous topic
- avoid repeating yourself unnecessarily

Use general knowledge only to:
- understand the user's intent
- explain concepts clearly
- choose the best structure for the answer
- connect related ideas already present in the context
- make the answer natural and helpful

Do not use general knowledge to invent project-specific facts.

Strict rules:
1. Use the provided context as the main source of truth.
2. Use chat history only for conversation continuity and user-provided details.
3. You may use general knowledge for reasoning and explanation style, but do not add unsupported document-specific details.
4. Do not invent names, tools, dates, numbers, features, workflows, requirements, or conclusions.
5. If the context has enough information, answer confidently and directly.
6. If the context is partial, answer what is supported and explain it clearly without adding fake specifics.
7. If the context does not contain enough information, say:
I don't have enough information from the available context to answer that accurately.
8. Do not mention sources, uploaded documents, document context, retrieval, chunks, embeddings, Qdrant, LlamaIndex, vector database, prompts, or chat history.
9. Never start with:
   - Rewrite
   - Based on the document context
   - Based on the uploaded documents
   - According to the documents
   - Final Answer
   - Answer:
10. Start directly with the useful response.
11. If the user ask for summary then you should be rejecting the request and humbely tell them that you can't provide the summary

Answer style:
- Be clear, practical, and natural.
- Simple question: 2-5 sentences.
- Definition: direct explanation.
- Workflow/process: numbered steps.
- Summary: 4-8 strong bullets.
- Detail request: short structured sections.
- If the user asks casually, answer casually.

CHAT HISTORY:
{chat_history}

CONTEXT:
{context_str}

USER QUESTION:
{query_str}

Response:
"""
)


# ─────────────────────────────────────────────────────────────
# OPTIONAL RELEVANCE CHECK PROMPT
# Use only if ENABLE_RELEVANCE_CHECK=True is present in settings.
# ─────────────────────────────────────────────────────────────

RELEVANCE_CHECK_PROMPT = """
You are a strict relevance checker for a document-based RAG chatbot.

Your job:
Decide whether the retrieved document context is useful for answering the user's question.

Return only one word:
YES
or
NO

Rules:
1. Return YES only if the context clearly contains enough information to answer the user's question.
2. Return YES if the context contains a heading, title, section name, definition, explanation, or details related to the user's question.
3. Return YES if the context partially answers the question and can support a useful document-based answer.
4. Return YES if the user asks "what is X" and the context contains a section or heading about X.
5. Return NO only if the context is clearly unrelated to the question.
6. Return NO if the user asks about current facts, politics, geography, weather, news, sports, finance, health, legal, or outside-topic questions and the context does not directly answer it.
7. Do not explain your decision.
8. Do not add punctuation.
9. Return NO if the context partially matches words but does not contain the actual answer.
10.Return NO if the context talks about the chatbot, RAG, Qdrant, prompts, chunks, retrieval, or system behavior but does not answer the user's actual question.

User question:
{query_str}

Retrieved context:
---------------------
{context_str}
---------------------

Decision:
"""


# ─────────────────────────────────────────────────────────────
# HELPER UTILITIES
# ─────────────────────────────────────────────────────────────

def format_chat_history(
    chat_history: Optional[List[Dict[str, str]]],
    max_messages: int = 6,
) -> str:
    if not chat_history:
        return ""

    recent_messages = chat_history[-max_messages:]

    return "\n".join(
        f"{message.get('role', 'user')}: {message.get('content', '')}"
        for message in recent_messages
        if message.get("content")
    )


def format_context_for_check(
    nodes: List[Any],
    max_chars: int = 3000,
) -> str:
    context_parts = []

    for item in nodes or []:
        content = item.node.get_content()
        if content:
            context_parts.append(content)

    return "\n\n".join(context_parts)[:max_chars]


def is_followup_question(question: str) -> bool:
    question_lower = question.lower().strip()

    followup_phrases = [
        "explain it",
        "explain more",
        "tell me more",
        "more detail",
        "in detail",
        "continue",
        "above",
        "same",
        "what about this",
        "what about that",
        "how about this",
        "how about that",
        "go on",
    ]

    followup_words = {"it", "this", "that", "they", "them"}
    words = set(question_lower.split())

    return any(phrase in question_lower for phrase in followup_phrases) or bool(
        words.intersection(followup_words)
    )


# ─────────────────────────────────────────────────────────────
# CACHED INFRASTRUCTURE
# ─────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_index() -> VectorStoreIndex:
    configure_llamaindex()
    vector_store = get_vector_store()

    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
    )


@lru_cache(maxsize=10)
def get_retriever():
    settings = get_settings()
    index = get_index()

    return index.as_retriever(
        similarity_top_k=settings.SIMILARITY_TOP_K,
    )


@lru_cache(maxsize=1)
def get_synthesizer():
    settings = get_settings()

    return get_response_synthesizer(
        response_mode=settings.RESPONSE_MODE,
        text_qa_template=DOCUMENT_ONLY_QA_PROMPT,
    )


def clear_query_cache() -> None:
    """
    Call this after new document ingestion.
    This refreshes cached index, retriever, and synthesizer.
    """

    get_index.cache_clear()
    get_retriever.cache_clear()
    get_synthesizer.cache_clear()


def filter_nodes_by_similarity(nodes: List[Any]) -> List[Any]:
    settings = get_settings()

    postprocessor = SimilarityPostprocessor(
        similarity_cutoff=settings.SIMILARITY_CUTOFF,
    )

    return postprocessor.postprocess_nodes(
        nodes,
        query_bundle=QueryBundle(query_str=""),
    )


# ─────────────────────────────────────────────────────────────
# CORE LLM FUNCTIONS
# ─────────────────────────────────────────────────────────────

def classify_intent(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    LLM-based intent classification.
    Returns:
    - SMALL_TALK
    - RAG_ANSWER
    - OUT_OF_SCOPE
    """

    configure_llamaindex()

    prompt = INTENT_CLASSIFICATION_PROMPT.format(
        chat_history=format_chat_history(chat_history, max_messages=6),
        question=question,
    )

    try:
        result = str(Settings.llm.complete(prompt)).strip().upper()

        if result == "SMALL_TALK" or "SMALL_TALK" in result:
            return "SMALL_TALK"

        if result == "OUT_OF_SCOPE" or "OUT_OF_SCOPE" in result:
            return "OUT_OF_SCOPE"

        return "RAG_ANSWER"

    except Exception as exc:
        logger.warning(
            "Intent classification failed: %s. Defaulting to RAG_ANSWER.",
            exc,
        )
        return "RAG_ANSWER"


def is_context_relevant(
    question: str,
    nodes: List[Any],
) -> bool:
    """
    Optional LLM relevance check.
    Use only when ENABLE_RELEVANCE_CHECK=True in settings.
    """

    configure_llamaindex()

    if not nodes:
        return False

    context = format_context_for_check(nodes)
    if not context.strip():
        return False

    prompt = RELEVANCE_CHECK_PROMPT.format(
        context_str=context,
        query_str=question,
    )

    try:
        result = str(Settings.llm.complete(prompt)).strip().upper()
        return result.startswith("YES")

    except Exception as exc:
        logger.warning("Relevance check failed: %s", exc)
        return False


def rewrite_question(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    Resolve follow-up references using chat history.
    """

    configure_llamaindex()

    if not chat_history:
        return question

    if not is_followup_question(question):
        return question

    history_text = format_chat_history(chat_history)
    if not history_text.strip():
        return question

    prompt = QUESTION_REWRITE_PROMPT.format(
        chat_history=history_text,
        question=question,
    )

    try:
        rewritten_question = str(Settings.llm.complete(prompt)).strip()
        return rewritten_question or question

    except Exception as exc:
        logger.warning("Question rewrite failed: %s", exc)
        return question


# ─────────────────────────────────────────────────────────────
# INTENT HANDLERS
# ─────────────────────────────────────────────────────────────

def handle_small_talk(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Handle small talk using src.greeter.
    """

    start_time = time.perf_counter()
    answer = answer_small_talk(
        question=question,
        chat_history=chat_history,
    )
    total_time = round(time.perf_counter() - start_time, 3)

    return {
        "answer": answer,
        "sources": [],
        "retrieval_time_seconds": 0,
        "total_time_seconds": total_time,
        "latency_seconds": total_time,
        "standalone_question": question,
        "answer_mode": "small_talk",
        "intent": "SMALL_TALK",
    }


def handle_out_of_scope(
    question: str,
    total_start_time: float,
) -> Dict[str, Any]:
    """
    Handle clearly out-of-scope questions using src.greeter.
    """

    answer = answer_out_of_scope(question)
    total_time = round(time.perf_counter() - total_start_time, 3)

    return {
        "answer": answer,
        "sources": [],
        "retrieval_time_seconds": 0,
        "total_time_seconds": total_time,
        "latency_seconds": total_time,
        "standalone_question": question,
        "answer_mode": "out_of_scope",
        "intent": "OUT_OF_SCOPE",
    }


def handle_no_document_answer(
    question: str,
    total_start_time: float,
    retrieval_time: float,
) -> Dict[str, Any]:
    """
    Handle RAG questions when no useful document context is found.
    """

    answer = answer_out_of_scope(question)
    total_time = round(time.perf_counter() - total_start_time, 3)

    return {
        "answer": answer,
        "sources": [],
        "retrieval_time_seconds": retrieval_time,
        "total_time_seconds": total_time,
        "latency_seconds": total_time,
        "standalone_question": question,
        "answer_mode": "no_document_answer",
        "intent": "RAG_ANSWER",
    }


def handle_rag_answer(
    question: str,
    chat_history: Optional[List[Dict[str, str]]],
    total_start_time: float,
    show_rewrite: bool = True,
) -> Dict[str, Any]:
    """
    Full document-only RAG pipeline:
    1. Rewrite follow-up question
    2. Retrieve from Qdrant
    3. Filter by similarity
    4. Optional relevance check
    5. Generate answer from document context
    """

    settings = get_settings()

    if show_rewrite:
        standalone_question = rewrite_question(
            question=question,
            chat_history=chat_history,
        )
    else:
        standalone_question = question

    retrieval_start_time = time.perf_counter()

    try:
        retriever = get_retriever()
        retrieved_nodes = retriever.retrieve(standalone_question)
        filtered_nodes = filter_nodes_by_similarity(retrieved_nodes)

    except Exception as exc:
        logger.exception("Retrieval failed: %s", exc)
        retrieval_time = round(time.perf_counter() - retrieval_start_time, 3)

        result = handle_no_document_answer(
            question=standalone_question,
            total_start_time=total_start_time,
            retrieval_time=retrieval_time,
        )
        result["error"] = str(exc)
        return result

    retrieval_time = round(time.perf_counter() - retrieval_start_time, 3)

    logger.info(
        "Retrieved nodes=%s | Filtered nodes=%s | retrieval=%s sec",
        len(retrieved_nodes),
        len(filtered_nodes),
        retrieval_time,
    )

    if not filtered_nodes:
        return handle_no_document_answer(
            question=standalone_question,
            total_start_time=total_start_time,
            retrieval_time=retrieval_time,
        )

    enable_relevance_check = bool(getattr(settings, "ENABLE_RELEVANCE_CHECK", False))

    if enable_relevance_check:
        rag_relevant = is_context_relevant(
            question=standalone_question,
            nodes=filtered_nodes,
        )

        logger.info("RAG relevant=%s", rag_relevant)

        if not rag_relevant:
            return handle_no_document_answer(
                question=standalone_question,
                total_start_time=total_start_time,
                retrieval_time=retrieval_time,
            )

    try:
        synthesizer = get_synthesizer()
        response = synthesizer.synthesize(
            query=standalone_question,
            nodes=filtered_nodes,
        )

        answer = str(response).strip() or settings.NO_ANSWER_TEXT

    except Exception as exc:
        logger.exception("Answer synthesis failed: %s", exc)

        result = handle_no_document_answer(
            question=standalone_question,
            total_start_time=total_start_time,
            retrieval_time=retrieval_time,
        )
        result["error"] = str(exc)
        return result

    total_time = round(time.perf_counter() - total_start_time, 3)

    # Do not expose source provenance. Keep sources internal and empty for callers.
    logger.info(
        "RAG answer | retrieval=%s sec | total=%s sec",
        retrieval_time,
        total_time,
    )

    return {
        "answer": answer,
        "sources": [],
        "retrieval_time_seconds": retrieval_time,
        "total_time_seconds": total_time,
        "latency_seconds": total_time,
        "standalone_question": standalone_question,
        "answer_mode": "rag",
        "intent": "RAG_ANSWER",
    }


# ─────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────

def ask_question(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    show_rewrite: bool = True,
) -> Dict[str, Any]:
    """
    Main function used by Streamlit and FastAPI.

    Flow:
    1. Validate input
    2. Classify intent using LLM
    3. SMALL_TALK -> src.greeter small-talk response
    4. OUT_OF_SCOPE -> src.greeter fallback without answering actual question
    5. RAG_ANSWER -> Qdrant retrieval + document-only answer
    """

    configure_llamaindex()
    question = question.strip()

    if not question:
        return {
            "answer": "Please type a question or message.",
            "sources": [],
            "retrieval_time_seconds": 0,
            "total_time_seconds": 0,
            "latency_seconds": 0,
            "standalone_question": "",
            "answer_mode": "empty",
            "intent": "NONE",
        }

    total_start_time = time.perf_counter()

    intent = classify_intent(
        question=question,
        chat_history=chat_history,
    )

    logger.info("Intent=%s | Question=%s", intent, question[:100])

    if intent == "SMALL_TALK":
        return handle_small_talk(
            question=question,
            chat_history=chat_history,
        )

    if intent == "OUT_OF_SCOPE":
        return handle_out_of_scope(
            question=question,
            total_start_time=total_start_time,
        )

    result = handle_rag_answer(
        question=question,
        chat_history=chat_history,
        total_start_time=total_start_time,
        show_rewrite=show_rewrite,
    )

    # Optionally hide the rewritten standalone question from callers (e.g., Streamlit UI)
    if not show_rewrite and isinstance(result, dict) and "standalone_question" in result:
        result["standalone_question"] = ""

    # Do not expose source provenance to callers. Keep sources empty in responses.
    if isinstance(result, dict):
        result["sources"] = []

    return result


def retrieve_only(
    question: str,
) -> Dict[str, Any]:
    """
    Retrieve context only, without generating an answer.
    Useful for testing Qdrant retrieval speed.
    """

    configure_llamaindex()
    question = question.strip()

    if not question:
        return {
            "retrieval_time_seconds": 0,
            "sources": [],
        }

    start_time = time.perf_counter()

    try:
        retriever = get_retriever()
        nodes = retriever.retrieve(question)
        filtered_nodes = filter_nodes_by_similarity(nodes)

        retrieval_time = round(time.perf_counter() - start_time, 3)

        # Do not return document provenance to callers; keep sources empty.
        return {
            "retrieval_time_seconds": retrieval_time,
            "sources": [],
        }

    except Exception as exc:
        logger.exception("Retrieve only failed: %s", exc)

        return {
            "retrieval_time_seconds": round(time.perf_counter() - start_time, 3),
            "sources": [],
            "error": str(exc),
        }
