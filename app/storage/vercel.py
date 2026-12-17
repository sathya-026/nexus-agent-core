from app.config import settings

from vercel import blob
from vercel.api import session


async def resolve_credentials() -> blob.BlobCredentials:
    return blob.BlobCredentials(
        token=settings.blob_read_write_token,
        store_id=settings.blob_store_id,
    )

async def download_file(path_name: str, access: str = "private") -> bytes:
    """
    Download a file from vercel blob and return its raw bytes.

    Args:
        path_name: The S3 object key to fetch.
        access: The access level of the blob (e.g. "private").
    returns:
        Raw file bytes.
    """

    try:
        options = blob.BlobServiceOptions(credentials_factory=resolve_credentials)
        async with session(service_options=[options]):
            result = await blob.get_blob(path_name, access=access)
    except blob.BlobNotFoundError as e:
        raise RuntimeError(f"Vercel Blob download failed: {e}") from e
    except blob.BlobError as e:
        raise RuntimeError(f"Vercel Blob download failed: {e}") from e
        
    return result.body