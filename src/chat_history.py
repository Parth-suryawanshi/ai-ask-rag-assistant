"""Chat history management with JSON persistence."""

import json
import atexit
from pathlib import Path
from typing import Any
import logging

logger = logging.getLogger(__name__)

# Temporary chat history file path
CHAT_HISTORY_FILE = Path(".chat_history_temp.json")


def save_chat_history(messages: list[dict[str, str]]) -> None:
    """
    Save chat history to a JSON file.
    
    Args:
        messages: List of message dictionaries with 'role' and 'content' keys
    """
    try:
        with open(CHAT_HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(messages, f, indent=2, ensure_ascii=False)
        logger.debug(f"Chat history saved to {CHAT_HISTORY_FILE}")
    except Exception as e:
        logger.error(f"Failed to save chat history: {e}")


def load_chat_history() -> list[dict[str, str]]:
    """
    Load chat history from JSON file if it exists.
    
    Returns:
        List of message dictionaries, or empty list if file doesn't exist
    """
    try:
        if CHAT_HISTORY_FILE.exists():
            with open(CHAT_HISTORY_FILE, "r", encoding="utf-8") as f:
                messages = json.load(f)
            logger.debug(f"Chat history loaded from {CHAT_HISTORY_FILE}")
            return messages
    except Exception as e:
        logger.error(f"Failed to load chat history: {e}")
    
    return []


def delete_chat_history() -> None:
    """Delete the chat history JSON file."""
    try:
        if CHAT_HISTORY_FILE.exists():
            CHAT_HISTORY_FILE.unlink()
            logger.info(f"Chat history deleted: {CHAT_HISTORY_FILE}")
    except Exception as e:
        logger.error(f"Failed to delete chat history: {e}")


def cleanup_on_exit() -> None:
    """Clean up chat history file when the application exits."""
    delete_chat_history()


# Register cleanup function to run when the program exits
atexit.register(cleanup_on_exit)
