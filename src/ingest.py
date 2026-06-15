import logging
from pathlib import Path 
from typing import Dict, List
from llama_index.core import Settings, SimpleDirectoryReader

from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from src.config import get_settings
from src.llama_config import configure_llamaindex


from src.qdrant_store import(
    delete_existing_file_points,
    ensure_payload_indexes,
    get_vector_store,
    reset_collection_if_needed,
)

#logger=tool used for logging info, warnings, and errors in the ingestion process.
logger = logging.getLogger(__name__)


SUPPORTED_SUFFIXES = {
   ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".csv",
    ".html",
    ".htm",
}


def file_metadata(file_path: str) -> Dict[str, str]:
    path = Path(file_path)

    return {
        "file_name": path.name,
        "file_path": str(path.resolve()),
        "doc_type": path.suffix.lower().replace(".", ""),
        "source": path.name,
    }


def list_supported_files(data_dir: Path) -> List[Path]:
    return [
        file_path
        for file_path in data_dir.rglob("*")
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_SUFFIXES
    ]

def ingest_directory(data_dir:str | None = None, reset:bool = False) -> Dict[str, int | str]:
    configure_llamaindex()
    settings = get_settings()
    
    input_dir = Path(data_dir or settings.DATA_DIR)
    input_dir.mkdir(parents=True, exist_ok=True)

    
    files = list_supported_files(input_dir)
    
    if not files:
        return{
            "status": "empty",
            "message": f"No supported files found in {input_dir}",
            "documents": 0,
            "nodes": 0,
        }
        
    reset_collection_if_needed(reset=reset)
    vector_store = get_vector_store()
    ensure_payload_indexes()
    
    splitter = SentenceSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )   
    
    pipeline = IngestionPipeline(
        transformations=[
            splitter,
            Settings.embed_model,
        ],
        vector_store=vector_store,
    )
    
    reader = SimpleDirectoryReader(
        input_dir=str(input_dir),
        recursive=True,
        filename_as_id=True,
        file_metadata=file_metadata,
        raise_on_error=False,
    )
    
    total_docs = 0
    total_nodes = 0
    
    logger.info("starting ingestion from directory: %s", input_dir)
    
    for docs in reader.iter_data(show_progress=True):
        if not docs:
            continue
        
        file_path = {
            doc.metadata.get("file_path")
            for doc in docs
            if doc.metadata.get("file_path")
        }
        
        
        #Before ingesting new data, we delete old chunks for the same file to prevent duplicates.
        for file_path in file_path:
            delete_existing_file_points(file_path=file_path)
        
        # Run ingestion Pipeline
        
        nodes = pipeline.run(
            documents=docs,
            show_progress= True,
        )
        
        #Adds processed document count and node count.
        total_docs += len(docs)
        total_nodes += len(nodes)
        
        #Logs how many documents and nodes were processed in this batch.
        logger.info(
             "Ingested batch: documents=%s nodes=%s",
              len(docs),
              len(nodes),
            )
        
    ensure_payload_indexes()
 
    return {
        "status": "success",
        "message": "Documents indexed successfully.",
        "documents": total_docs,
        "nodes": total_nodes,

    }
        