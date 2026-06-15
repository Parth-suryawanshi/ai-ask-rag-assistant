import logging
from typing import Tuple

from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient, QdrantClient, models

from src.config import get_settings

logger = logging.getLogger(__name__)


def get_qdrant_clients() -> Tuple[QdrantClient, AsyncQdrantClient]:
    settings = get_settings()
    
    api_key = settings.QDRANT_API_KEY or None
    
    client = QdrantClient(
        url=settings.QDRANT_URL,
        api_key=api_key,
        timeout=settings.QDRANT_TIMEOUT,
        check_compatibility=False,
    )
    
    async_client = AsyncQdrantClient(
        url=settings.QDRANT_URL,
        api_key=api_key,
        timeout=settings.QDRANT_TIMEOUT,
        check_compatibility=False,
    )
    
    return client, async_client

# This Connects a llamaindex with your qdrant collection

def get_vector_store() -> QdrantVectorStore:
    settings = get_settings()

    client, async_client = get_qdrant_clients()

    return QdrantVectorStore(
        client=client,
        aclient=async_client,
        collection_name=settings.QDRANT_COLLECTION_NAME,
        batch_size=settings.QDRANT_BATCH_SIZE,
    )
    
def reset_collection_if_needed(reset: bool = False) -> None:
    """
    Optionally delete and recreate the Qdrant collection.
    This completely clears all embeddings and metadata.
    
    Args:
        reset: If True, deletes the collection and all its data.
    """
    if not reset:
        return
    
    settings = get_settings()
    client, _ = get_qdrant_clients()
    
    if client.collection_exists(settings.QDRANT_COLLECTION_NAME):
        logger.warning(
            "🗑️  RESET: Deleting Qdrant collection '%s' - all embeddings and metadata will be removed.",
            settings.QDRANT_COLLECTION_NAME
        )
        client.delete_collection(settings.QDRANT_COLLECTION_NAME)
        logger.info("✅ Collection deleted successfully. Collection will be recreated on next ingest.")
    else:
        logger.info("ℹ️  Collection '%s' does not exist. Nothing to delete.", settings.QDRANT_COLLECTION_NAME)
        

def delete_existing_file_points(doc_id: str) -> None:
    settings = get_settings()
    client, _ = get_qdrant_clients()
    
    if not client.collection_exists(settings.QDRANT_COLLECTION_NAME):
        logger.debug(
            "Collection '%s' does not exist yet. Skipping delete for doc_id: %s",
            settings.QDRANT_COLLECTION_NAME,
            doc_id,
        )
        return
    
    try:
        client.delete(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="_doc_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
            )
        ),
        wait=True,
        )
         
        logger.info("Deleted old chunks for doc_id: %s", doc_id)
        
    except Exception as exc:
        logger.warning(
            "Could not delete old chunks for doc_id: %s. Error: %s",
            doc_id,
            exc,
        )
        
        
def ensure_payload_indexes() -> None:
    settings = get_settings()
    client, _ = get_qdrant_clients()
    
    if not client.collection_exists(settings.QDRANT_COLLECTION_NAME):
        logger.debug(
            "Collection '%s' does not exist yet. Skipping payload index creation.",
            settings.QDRANT_COLLECTION_NAME,
        )
        return
    
    
    for field_name in ["_doc_id", "doc_type"]:
        try:
            client.create_payload_index(
                collection_name=settings.QDRANT_COLLECTION_NAME,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )
            
            logger.info("✅ Payload index created for field: %s", field_name)

            
        except Exception as exc:
            logger.debug(
                "Payload index not created for %s (may already exist): %s",
                field_name,
                exc,
            )