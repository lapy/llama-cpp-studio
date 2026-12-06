"""Canonical cross-engine version list surface.

The shared version store is one list for every engine (rows carry their engine
identity). Per-engine reads and mutations live under
``/api/engines/{engine_id}/versions...``; this route is the one cross-engine
read the Engines page needs before it partitions rows client-side. It is the
replacement for the llama-named legacy list and preserves its row bytes while
both surfaces exist.
"""

from fastapi import APIRouter

from backend.concurrency import run_blocking
from backend.engines.llama_cpp.build_service import _list_llama_versions_payload

router = APIRouter()


@router.get("", operation_id="engine_versions_list")
async def list_engine_versions():
    """Every installed engine version, in the shared row shape."""
    return await run_blocking(_list_llama_versions_payload)
