from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RebuildKBRequest(BaseModel):
    folder_path: Optional[str] = Field(
        None, description="文档目录路径，为空则使用配置中的 DOCS_FOLDER"
    )
    drop_old: bool = Field(True, description="是否删除已有 collection 后重建")


class RebuildKBResponse(BaseModel):
    success: bool
    message: str
    folder_path: str
    documents_count: int
    chunks_count: int
    parsed_files: List[str]
    failed_files: List[Dict[str, Any]]
    collection_name: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="检索条数，默认 5")


class SourceItem(BaseModel):
    file_name: str
    source: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceItem]


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(None, ge=1, le=20)


class RetrieveResponse(BaseModel):
    question: str
    sources: List[SourceItem]


class KBStatusResponse(BaseModel):
    milvus_connected: bool
    collection_name: str
    milvus_host: str
    milvus_port: str
    message: str
