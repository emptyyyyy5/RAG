import os
import shutil
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import get_settings
from app.schemas import KBStatusResponse, RebuildKBRequest, RebuildKBResponse
from app.services.document_parser import SUPPORTED_EXTENSIONS
from app.services.kb_service import get_kb_service
from app.services.rag_service import get_rag_service

SUPPORTED_FORMATS_DESC = " / ".join(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS)

router = APIRouter(prefix="/api/kb", tags=["知识库"])


@router.post("/rebuild", response_model=RebuildKBResponse, summary="从目录重建向量库")
def rebuild_knowledge_base(body: RebuildKBRequest) -> RebuildKBResponse:
    try:
        result = get_kb_service().rebuild(
            folder_path=body.folder_path,
            drop_old=body.drop_old,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"重建失败：{e}") from e

    return RebuildKBResponse(
        success=result["success"],
        message=result["message"],
        folder_path=result["folder_path"],
        documents_count=result["documents_count"],
        chunks_count=result["chunks_count"],
        parsed_files=result["parsed_files"],
        failed_files=result["failed_files"],
        collection_name=result["collection_name"],
    )


@router.post("/upload", response_model=RebuildKBResponse, summary="上传文档并重建向量库")
async def upload_and_rebuild(
    files: List[UploadFile] = File(
        ...,
        description="doc / docx / txt / pdf / png / jpg / jpeg / bmp 文件",
    ),
    drop_old: bool = Form(True, description="是否删除已有 collection 后重建"),
) -> RebuildKBResponse:
    settings = get_settings()
    upload_root = os.path.abspath(settings.upload_dir)

    if os.path.exists(upload_root):
        shutil.rmtree(upload_root)
    os.makedirs(upload_root, exist_ok=True)

    saved_count = 0
    for upload in files:
        filename = upload.filename or ""
        ext = os.path.splitext(filename)[-1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue
        dest_path = os.path.join(upload_root, os.path.basename(filename))
        content = await upload.read()
        with open(dest_path, "wb") as f:
            f.write(content)
        saved_count += 1

    if saved_count == 0:
        raise HTTPException(
            status_code=400,
            detail=f"未收到有效文件，仅支持 {SUPPORTED_FORMATS_DESC}",
        )

    try:
        result = get_kb_service().rebuild(folder_path=upload_root, drop_old=drop_old)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"上传重建失败：{e}") from e

    return RebuildKBResponse(
        success=result["success"],
        message=result["message"],
        folder_path=result["folder_path"],
        documents_count=result["documents_count"],
        chunks_count=result["chunks_count"],
        parsed_files=result["parsed_files"],
        failed_files=result["failed_files"],
        collection_name=result["collection_name"],
    )


@router.get("/status", response_model=KBStatusResponse, summary="检查 Milvus 连接状态")
def knowledge_base_status() -> KBStatusResponse:
    settings = get_settings()
    try:
        get_rag_service().retrieve("连接测试", top_k=1)
        return KBStatusResponse(
            milvus_connected=True,
            collection_name=settings.collection_name,
            milvus_host=settings.milvus_host,
            milvus_port=settings.milvus_port,
            message="向量库连接正常",
        )
    except Exception as e:
        return KBStatusResponse(
            milvus_connected=False,
            collection_name=settings.collection_name,
            milvus_host=settings.milvus_host,
            milvus_port=settings.milvus_port,
            message=f"向量库连接失败：{e}",
        )
