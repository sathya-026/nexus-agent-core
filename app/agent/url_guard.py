import asyncio
import ipaddress
import socket
from urllib.parse import urlsplit


class UnsafeUrlError(Exception):
    """URL is not allowed as an external MCP endpoint."""


async def assert_public_url(url: str) -> None:
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        raise UnsafeUrlError("Invalid URL") from None
    if parts.scheme not in ("http", "https") or not host:
        raise UnsafeUrlError("Only http(s) URLs are allowed")

    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise UnsafeUrlError("Host could not be resolved") from None

    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if not ip.is_global or ip.is_multicast:
            raise UnsafeUrlError("URL points to a non-public address")