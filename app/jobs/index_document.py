"""
index_document job: download → extract → chunk → embed, then store.

Chunks, document status and job status are written in one transaction.
"""
import asyncio

from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.query_router import invalidate_route_cache
from app.common.constants import AnalyticEvent
from app.common.file_helper import extract_text
from app.core.observability import event_set, event_stage
from app.db.analytics import log_event
from app.db.documents import fetch_document, replace_chunks, set_status
from app.jobs.queue import Job
from app.jobs.types import Commit, PermanentJobError
from app.rag.chunker import chunk_text
from app.rag.embedder import embed_chunks
from app.storage.vercel import download_file


async def _nothing(db: AsyncSession) -> None:
    return None


class IndexDocument:
    def __init__(self, sessions: async_sessionmaker[AsyncSession], redis: Redis) -> None:
        self._sessions = sessions
        self._redis = redis

    async def run(self, job: Job) -> Commit:
        document_id: str = job.input["document_id"]
        async with self._sessions() as db:
            document = await fetch_document(db, document_id, job.agent_id)
        if document is None:  # deleted while queued
            event_set(skipped="document_deleted")
            return _nothing
        event_set(file_type=document.file_type)

        event_stage("download")
        file_bytes = await download_file(document.s3_key, access="private")
        event_set(file_bytes=len(file_bytes))

        # Parsing and tokenizing are CPU-bound: keep them off the event loop, which
        # also serves chat requests and job heartbeats
        event_stage("extract")
        try:
            raw_text = await asyncio.to_thread(extract_text, file_bytes, document.file_type)
        except Exception as exc:
            raise PermanentJobError(f"Text extraction failed: {exc}") from exc
        event_set(chars=len(raw_text))
        if not raw_text.strip():
            raise PermanentJobError("Document produced no extractable text")

        event_stage("chunk")
        chunks = await asyncio.to_thread(chunk_text, raw_text)
        event_set(chunks=len(chunks))
        if not chunks:
            raise PermanentJobError("Chunker produced no chunks from document text")

        event_stage("embed")
        embeddings = await embed_chunks(chunks)
        if len(embeddings) != len(chunks):
            raise RuntimeError(
                f"Embedding count mismatch: {len(embeddings)} vectors for {len(chunks)} chunks"
            )

        async def commit(db: AsyncSession) -> None:
            event_stage("store")
            await replace_chunks(db, document_id, job.agent_id, chunks, embeddings)
            await set_status(db, document_id, "indexed", chunk_count=len(chunks))

        return commit

    async def on_failed(self, db: AsyncSession, job: Job, error: str) -> None:
        await set_status(db, job.input["document_id"], "failed")

    async def after(self, job: Job, succeeded: bool, error: str | None) -> None:
        payload: dict[str, str] = {"document_id": job.input["document_id"]}
        if succeeded:
            event_type = AnalyticEvent.DOCUMENT_INDEXED
        else:
            event_type = AnalyticEvent.DOCUMENT_INDEXING_FAILED
            payload["error"] = error or ""
        async with self._sessions() as db:
            await log_event(db, job.org_id, job.agent_id, event_type, payload)
        if succeeded:
            await invalidate_route_cache(self._redis, job.agent_id)
