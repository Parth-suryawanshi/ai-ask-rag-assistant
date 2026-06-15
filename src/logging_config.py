import logging
import tempfile
from pathlib import Path


def setup_logging() -> None:
    log_dir = Path(tempfile.gettempdir()) / "llamaindex_qdrant_rag"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "rag_app.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    # Reduce noisy watcher logs when running with auto-reload / watchfiles
    logging.getLogger("watchfiles").setLevel(logging.WARNING)
    logging.getLogger("watchfiles.main").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.error").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
