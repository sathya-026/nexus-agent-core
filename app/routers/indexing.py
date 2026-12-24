"""
Indexing router — called by NestJS after a document upload is confirmed.

Flow:
  1. User uploads file to S3 via NestJS (pre-signed URL)
  2. NestJS calls POST /indexing/index with { document_id, agent_id, s3_key }
  3. This router kicks off a background task: download → chunk → embed → store
  4. NestJS polls document status (pending → indexing → indexed / failed)
"""
import hmac
from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException
from pydantic import BaseModel

from app.config import settings
from app.rag.indexer import run_indexing_pipeline

from redis.asyncio import Redis
from app.core.redis import get_redis

router = APIRouter()


class IndexRequest(BaseModel):
    document_id: str
    agent_id: str
    org_id: str
    s3_key: str
    file_type: str


def _verify_internal(secret: str):
    """Reject calls that don't come from NestJS."""
    if not hmac.compare_digest(secret.encode(), settings.internal_secret.encode()):
        raise HTTPException(status_code=401, detail="Unauthorized internal call")


@router.post("/index")
async def index_document(
    req: IndexRequest,
    background_tasks: BackgroundTasks,
    x_internal_secret: str = Header(...),
    redis: Redis = Depends(get_redis),
):
    _verify_internal(x_internal_secret)

    background_tasks.add_task(
        run_indexing_pipeline,
        redis=redis,
        document_id=req.document_id,
        agent_id=req.agent_id,
        org_id=req.org_id,
        s3_key=req.s3_key,
        file_type=req.file_type,
    )
