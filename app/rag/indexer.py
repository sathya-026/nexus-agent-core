"""
RAG Step 3 — Indexer

Orchestrates the full indexing pipeline for a single document:
  S3 download → text extraction → chunking → embedding → DB insert

Called as a FastAPI BackgroundTask so the HTTP response returns immediately
and indexing happens asynchronously. Status is written to Postgres at each
stage so the dashboard can show live progress.

Failure handling:
  - Any exception at any step marks the document as "failed"
  - The error is logged to analytics_events for the dashboard
  - No partial state is left in document_chunks (we delete before re-indexing)
"""

import logging

from app.core.observability import bind, event_fail, event_set, event_stage, wide_event
from app.database import _ASYNC_SESSIONMAKER

from app.common.constants import AnalyticEvent
from app.db.analytics import log_event
from app.db.documents import insert_chunks, set_status
from botocore.exceptions import BotoCoreError, ClientError

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.common.file_helper import extract_text
from app.rag.chunker import chunk_text
from app.rag.embedder import embed_chunks
from app.storage.vercel import download_file
from vercel import blob


from app.agent.query_router import invalidate_route_cache
from redis.asyncio import Redis

logger = logging.getLogger(__name__)

# ── Main pipeline ─────────────────────────────────────────────────────────────

async def run_indexing_pipeline(
    redis: Redis,
    document_id: str,
    agent_id: str,
    org_id: str,
    s3_key: str,
    file_type: str,
) -> None:
    """BackgroundTask entry point: own DB session, own wide event.

    The task inherits the request's request_id, so these logs still correlate
    with the NestJS call that triggered it.
    """
    bind(document_id=document_id, agent_id=agent_id, org_id=org_id)
    async with wide_event("index_document"):
        event_set(file_type=file_type)
        async with _ASYNC_SESSIONMAKER() as db:
            await _index_document(db, redis, document_id, agent_id, org_id, s3_key, file_type)

async def _index_document(
    db: AsyncSession,
    redis: Redis,
    document_id: str,
    agent_id: str,
    org_id: str,
    s3_key: str,
    file_type: str,
) -> None:
    """
    Full indexing pipeline for one document. Meant to run as a background task.

    Args:
        document_id: UUID of the document row in Postgres.
        agent_id:    UUID of the agent this document belongs to.
        org_id:      UUID of the org (for analytics events).
        s3_key:      S3 object key to download the file from.
        file_type:   MIME type (e.g. "application/pdf").
    """
    
    try:        
        event_stage("mark_indexing")
        await set_status(db, document_id, "indexing")

        try:
            event_stage("download")
            file_bytes = await download_file(s3_key, access="private")
        except (BotoCoreError, ClientError) as e:
            raise RuntimeError(f"S3 download failed: {e}") from e

        try:
            event_set(file_bytes=len(file_bytes))
            event_stage("extract")
            raw_text = extract_text(file_bytes, file_type)
            event_set(chars=len(raw_text))
        except ValueError as e:
            raise RuntimeError(f"Text extraction failed: {e}") from e

        if not raw_text.strip():
            raise RuntimeError("Document produced no extractable text")

        # logger.info("Extracted %d characters", len(raw_text))

        event_stage("chunk")
        chunks = chunk_text(raw_text)
        event_set(chunks=len(chunks))

        if not chunks:
            raise RuntimeError("Chunker produced no chunks from document text")
        
        event_stage("embed")
        embeddings = await embed_chunks(chunks)

        if len(embeddings) != len(chunks):
            raise RuntimeError(
                f"Embedding count mismatch: {len(embeddings)} vectors for {len(chunks)} chunks"
            )

        event_stage("insert")
        await insert_chunks(db, document_id, agent_id, chunks, embeddings)

        event_stage("finalize")
        await set_status(db, document_id, "indexed", chunk_count=len(chunks))
        # logger.info("Indexing complete: %d chunks stored", len(chunks))        
        # ── Stage 8: Invalidate semantic router cache ───────────────────
        # So the new document is considered in routing decisions immediately.
        await invalidate_route_cache(redis, agent_id)

        await log_event(db, org_id, agent_id, AnalyticEvent.DOCUMENT_INDEXED, {
            "document_id": document_id,
            "chunk_count": len(chunks),
            "file_type": file_type,
        })

    except Exception as e:
        event_fail(e)
        try:
            await set_status(db, document_id, "failed")
            await log_event(db, org_id, agent_id, AnalyticEvent.DOCUMENT_INDEXING_FAILED, {
                "document_id": document_id,
                "error": str(e),
                "file_type": file_type,
            })
        except Exception as inner:
            logger.error("Failed to update error status: %s", inner)