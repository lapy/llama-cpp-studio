"""Host-level NVIDIA CUDA toolkit management.

CUDA is a host capability, not an engine: every GGUF/native engine may bind a
Studio-managed toolkit. These routes are the canonical host surface; the
shared implementation lives in the llama.cpp domain build service.
"""

from fastapi import APIRouter, Body

router = APIRouter()


def _legacy():
    from backend.engines.llama_cpp import build_service

    return build_service


@router.get("/status", operation_id="cuda_status")
async def cuda_status():
    return await _legacy().get_cuda_status()


@router.post("/install", operation_id="cuda_install")
async def cuda_install(request: dict = Body(...)):
    return await _legacy().install_cuda(request)


@router.get("/logs", operation_id="cuda_logs")
async def cuda_logs():
    return await _legacy().get_cuda_logs()


@router.post("/activate", operation_id="cuda_activate")
async def cuda_activate(request: dict = Body(...)):
    return await _legacy().activate_cuda(request)


@router.post("/uninstall", operation_id="cuda_uninstall")
async def cuda_uninstall(request: dict = Body(...)):
    return await _legacy().uninstall_cuda(request)


@router.post("/cleanup", operation_id="cuda_cleanup")
async def cuda_cleanup():
    return await _legacy().cleanup_cuda_installers()


@router.post("/cancel", operation_id="cuda_cancel")
async def cuda_cancel(payload: dict = Body(...)):
    return await _legacy().cuda_cancel(payload)
