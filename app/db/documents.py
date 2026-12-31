import logging
from typing import Any

from app.rag.chunker import Chunk

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.observability import db_error

logger = logging.getLogger(__name__)


async def fetch_indexed_documents(db: AsyncSession, agent_id: str) -> list[Any]:
    try:
        query = """SELECT name, description FROM documents WHERE agent_id = :agent_id AND status = :status"""
        result = await db.execute(
            text(query), {"agent_id": agent_id, "status": "indexed"}
        )
        return result.fetchall()
    except Exception as e:
        db_error("fetch_indexed_documents", e)
        raise

async def fetch_document(db: AsyncSession, document_id: str, agent_id: str) -> Any | None:
    result = await db.execute(
        text("SELECT s3_key, file_type FROM documents WHERE id = :id AND agent_id = :agent_id"),
        {"id": document_id, "agent_id": agent_id},
    )
    return result.first()


_INSERT_BATCH = 500  # Postgres caps the number of bind parameters per statement


async def replace_chunks(
    db: AsyncSession,
    document_id: str,
    agent_id: str,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    """
    Delete a document's chunks and insert the new ones, in multi-row batches.
    Does not commit: the job worker commits this with the job's status.
    """
    await db.execute(
        text("DELETE FROM document_chunks WHERE document_id = :doc_id"),
        {"doc_id": document_id},
    )

    for start in range(0, len(chunks), _INSERT_BATCH):
        rows: list[str] = []
        params: dict[str, Any] = {}
        batch = zip(chunks[start:start + _INSERT_BATCH], embeddings[start:start + _INSERT_BATCH])
        for i, (chunk, embedding) in enumerate(batch):
            rows.append(
                f"(:doc_id_{i}, :agent_id_{i}, :content_{i}, CAST(:vector_{i} AS vector), :chunk_index_{i})"
            )
            params[f"doc_id_{i}"] = document_id
            params[f"agent_id_{i}"] = agent_id
            params[f"content_{i}"] = chunk.content
            params[f"vector_{i}"] = [float(x) for x in embedding]
            params[f"chunk_index_{i}"] = chunk.chunk_index

        await db.execute(
            text(f"""
                INSERT INTO document_chunks
                    (document_id, agent_id, content, embedding, chunk_index)
                VALUES
                    {", ".join(rows)}
            """),
            params,
        )


async def set_status(
    db: AsyncSession, document_id: str, status: str, chunk_count: int = 0
) -> None:
    """Does not commit, and lets errors raise so the job is retried."""
    await db.execute(
        text("""
            UPDATE documents
            SET status = :status,
                chunk_count = CASE WHEN :chunk_count > 0 THEN :chunk_count ELSE chunk_count END
            WHERE id = :document_id
        """),
        {"status": status, "document_id": document_id, "chunk_count": chunk_count},
    )
