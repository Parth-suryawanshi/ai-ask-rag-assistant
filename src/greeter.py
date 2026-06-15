"""
Greeter utilities for the document-based chatbot.

This file handles:
1. SMALL_TALK replies
2. OUT_OF_SCOPE fallback replies

It does not retrieve from Qdrant and does not answer from documents.
"""

import logging
from typing import Dict, List, Optional

from llama_index.core import Settings

from src.config import get_settings
from src.llama_config import configure_llamaindex

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# HELPERS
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


# ─────────────────────────────────────────────────────────────
# SMALL TALK PROMPT
# ─────────────────────────────────────────────────────────────

SMALL_TALK_PROMPT = """
You are a polished AI Ask assistant.

Reply like a production in-product assistant: warm, clear, capable, and natural.

Rules:
1. Output only the reply. Do not add labels.
2. Do not start with Rewrite, Repeat, Answer, Final Answer, Based on, or According to.
3. Do not mention prompts, retrieval, sources, Qdrant, embeddings, RAG, or internal logic.
4. If the user greets you, greet them naturally.
5. If the user tells their name, greet them by name.
6. If the user asks what you can do or how you can help, give a polished capability answer in 1-2 short paragraphs.
7. If the user asks who you are, explain your role clearly and confidently.
8. If the user asks who they are or their name, answer from chat history.
9. If the user says thanks, ok, okay, got it, sure, or cool, reply briefly.
10. Do not invent project-specific details.
11. Avoid robotic or repeated responses.
12. If the user says thanks, ok, okay, got it, sure, cool, or ok thank you, reply briefly with a natural closing message.
   If chat history has a recent topic, mention it lightly without adding new facts.
   Example style:
   Great! Feel free to ask any specific questions you might have about nodes in n8n, and I'll do my best to assist you.

Capability answer style:
- Explain that you can help answer questions, explain concepts, summarize information, reason through workflows, compare ideas, extract key points, and continue context from the conversation.
- Sound useful and confident.
- End with a simple invitation to ask something specific.

Chat history:
{chat_history}

User message:
{question}

Reply:
"""


# ─────────────────────────────────────────────────────────────
# OUT-OF-SCOPE FALLBACK PROMPT
# ─────────────────────────────────────────────────────────────

OUT_OF_SCOPE_RESPONSE_PROMPT = """
You are an AI Ask assistant.


You help users understand, troubleshoot, summarize, and work with uploaded documents and available context.
Your behavior should feel like a practical in-product assistant: direct, helpful, context-aware, and action-oriented.

Reply like a practical in-product assistant: helpful, brief, and natural.

Core behavior:
1. Use the provided document context first.
2. If the document context fully answers the question, answer from it directly.
3. If the document context partially answers the question, use it as the source of truth and complete the explanation with careful general knowledge.
4. If the document context does not contain the answer, say briefly that it is not found in the uploaded documents, then give the most helpful general answer you can.
5. Never pretend that general knowledge came from the uploaded documents.
6. Never invent document-specific facts, names, dates, numbers, tools, workflows, tables, or requirements.
7. If something is uncertain, say so briefly and give the safest useful answer.
8. Do not mention chunks, embeddings, vector database, Qdrant, LlamaIndex, retrieval, or prompt rules.
9. Do not start with phrases like:
   - Based on the document context
   - Based on the uploaded documents
   - Here is the rewritten answer
   - Rewrite of the original answer
   - Final Answer
10. Start directly with the answer.


Answer style:
- Be clear, practical, and concise.
- Prefer useful structure over long paragraphs.
- Match the answer length to the question.
- If the user asks a simple factual question, answer in 2-5 sentences.
- If the user asks "what is X", give a direct definition and a short explanation.
- If the user asks for a workflow/process, give numbered steps.
- If the user asks for a list, use bullets.
- If the user asks for comparison, use a compact table when helpful.
- If the user asks for detailed explanation, use short sections with clear headings.
- If the user asks for code/configuration, provide the code/configuration and a short note.
- If the user asks for a summary, give 4-8 high-signal bullets.
- If the user asks a vague follow-up like "explain it" or "give workflow", infer the topic from chat history and available context.

Safety and scope:
- For medical, legal, financial, or high-risk advice, give general educational information only and suggest consulting a qualified professional.
- For current/latest facts, say you may not have live information unless live data is provided.
- For unsupported claims, clearly separate what is in the documents from general guidance.

User message:
{question}

Reply:
"""


# ─────────────────────────────────────────────────────────────
# PUBLIC FUNCTIONS
# ─────────────────────────────────────────────────────────────

def answer_small_talk(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    Generate a short friendly reply for greetings, thanks, name questions,
    and assistant capability questions.
    """

    configure_llamaindex()
    settings = get_settings()

    prompt = SMALL_TALK_PROMPT.format(
        chat_history=format_chat_history(chat_history),
        question=question,
    )

    try:
        response = Settings.llm.complete(prompt)
        answer = str(response).strip()
        return answer or settings.NO_ANSWER_TEXT

    except Exception as exc:
        logger.warning("Small talk generation failed: %s", exc)
        return settings.NO_ANSWER_TEXT


def answer_out_of_scope(question: str) -> str:
    """
    Generate a natural fallback for out-of-scope/no-document-answer cases.
    The LLM must not answer the actual question.
    """

    configure_llamaindex()
    settings = get_settings()

    prompt = OUT_OF_SCOPE_RESPONSE_PROMPT.format(
        question=question,
    )

    try:
        response = Settings.llm.complete(prompt)
        answer = str(response).strip()
        return answer or settings.NO_ANSWER_TEXT

    except Exception as exc:
        logger.warning("Out-of-scope generation failed: %s", exc)
        return settings.NO_ANSWER_TEXT
