"""Reserve one of the 100 lifetime slots for public lesson 06 RAG queries."""

import asyncio
import os
from collections.abc import AsyncIterator
from typing import Protocol


_PREFIX = "lesson06-public-rag-quota/"
_SLOTS = frozenset(f"{_PREFIX}{number:03d}" for number in range(1, 101))
_STORE_ID = "JBTqvXdIljojQGde"
_MARKER = "lesson06-public-rag-quota-initialized-v1"


class _BlobEntry(Protocol):
    @property
    def pathname(self) -> str: ...


class _BlobUpload(_BlobEntry, Protocol):
    @property
    def etag(self) -> str: ...


class _BlobClient(Protocol):
    def query_blobs(self, *, prefix: str, page_size: int) -> AsyncIterator[_BlobEntry]: ...

    async def put_blob(
        self,
        pathname: str,
        body: bytes,
        *,
        access: str,
        add_random_suffix: bool,
        allow_overwrite: bool,
    ) -> _BlobUpload: ...


async def _reserve(client: _BlobClient) -> bool:
    available = set(_SLOTS)
    async for entry in client.query_blobs(prefix=_PREFIX, page_size=len(_SLOTS)):
        if entry.pathname not in available:
            return False
        available.remove(entry.pathname)
        if not available:
            return False

    pathname = min(available)
    # The listing is advisory. A concurrent or stale reader may choose the same
    # slot, so only an acknowledged create at this exact pathname grants a query.
    uploaded = await client.put_blob(
        pathname,
        b"reserved\n",
        access="private",
        add_random_suffix=False,
        allow_overwrite=False,
    )
    return uploaded.pathname == pathname and bool(uploaded.etag)


async def reserve(*, client: _BlobClient | None = None) -> bool:
    """Grant one query after an acknowledged create. All other outcomes deny it.

    Preview and production must share the dedicated private store. Do not delete
    the reservation objects, rotate the store, or change the quota namespace.
    """
    try:
        async with asyncio.timeout(8):
            if client is not None:
                return await _reserve(client)

            from vercel import blob
            from vercel.api import session

            token = os.environ["BLOB_READ_WRITE_TOKEN"].strip()
            marker_etag = os.environ["LESSON06_QUOTA_MARKER_ETAG"].strip()
            if not token.startswith(f"vercel_blob_rw_{_STORE_ID}_") or not marker_etag:
                return False

            async def credentials() -> blob.BlobCredentials:
                return blob.BlobCredentials(token=token, store_id=_STORE_ID)

            options = blob.BlobServiceOptions(credentials_factory=credentials)
            async with session(service_options=[options]):
                marker = await blob.head_blob(_MARKER)
                if marker.pathname != _MARKER or marker.etag != marker_etag:
                    return False
                return await _reserve(blob)
    except Exception:
        # A write may have committed even if the acknowledgement was lost.
        return False
