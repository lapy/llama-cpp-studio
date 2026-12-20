"""Recorded request paths preserve business query parameters without credentials.

The inference proxy authenticates with ``?key=`` (and the documented ``api_key``
alias). Those credentials stop at the proxy boundary. Other query parameters are
part of the request contract and must survive capture, replay, and export.
"""

from __future__ import annotations


def strip_credential_pairs(query: str) -> str:
    """Drop key/api_key pairs from a raw query string, keeping the rest intact."""
    return "&".join(
        pair
        for pair in query.split("&")
        if pair and pair.partition("=")[0].lower() not in ("key", "api_key")
    )


def recorded_request_path(path: str, query_string: bytes | str) -> str:
    """Return the path plus the credential-free query string for replay/export."""
    raw = (
        query_string.decode("latin-1")
        if isinstance(query_string, bytes)
        else str(query_string or "")
    )
    query = strip_credential_pairs(raw)
    recorded = f"{path}?{query}" if query else path
    return recorded[:4096]
