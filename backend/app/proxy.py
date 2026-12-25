import ipaddress
from fastapi import Request

from .config import TRUSTED_PROXIES


def _trusted_proxy(value: str) -> bool:
    try:
        ip = ipaddress.ip_address(value)
        for configured in TRUSTED_PROXIES:
            if "/" in configured:
                if ip in ipaddress.ip_network(configured, strict=False):
                    return True
            elif ip == ipaddress.ip_address(configured):
                return True
    except (ValueError, TypeError):
        return False
    return False


def client_ip(request: Request) -> str:
    peer = request.client.host if request.client else ""
    try:
        ipaddress.ip_address(peer)
    except ValueError:
        return "unknown"

    if not _trusted_proxy(peer):
        return peer

    forwarded = request.headers.get("x-forwarded-for")
    if not forwarded:
        return peer

    chain = [value.strip() for value in forwarded.split(",")]
    if not chain or any(not value for value in chain):
        return peer

    try:
        parsed = [ipaddress.ip_address(value) for value in chain]
    except ValueError:
        return peer

    # Walk from the rightmost hop toward the client. Forwarded addresses are
    # trusted only while they belong to the explicitly configured proxy chain.
    for value in reversed(parsed):
        if _trusted_proxy(str(value)):
            continue
        return str(value)
    return peer
