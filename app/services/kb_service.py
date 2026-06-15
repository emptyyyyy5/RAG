from typing import Any, Dict, Optional

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Milvus
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.services.document_parser import load_documents_from_folder
from app.services.rag_service import get_rag_service


class KnowledgeBaseService:
    def rebuild(
        self,
        folder_path: Optional[str] = None,
        drop_old: bool = True,
    ) -> Dict[str, Any]:
        settings = get_settings()
        if not settings.dashscope_api_key:
            raise ValueError("未配置 DASHSCOPE_API_KEY，请在环境变量或 .env 中设置")

        target_folder = folder_path or settings.docs_folder
        load_result = load_documents_from_folder(target_folder)

        if not load_result.documents:
            return {
                "success": False,
                "message": "未找到可解析的文档，请检查路径或文件格式",
                "folder_path": target_folder,
                "documents_count": 0,
                "chunks_count": 0,
                "parsed_files": load_result.parsed_files,
                "failed_files": load_result.failed_files,
                "collection_name": settings.collection_name,
            }

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=[
                "\n第",
                "\n一、",
                "\n二、",
                "\n三、",
                "\n（一）",
                "\n（二）",
                "\n\n",
                "\n",
                "。",
                "；",
                "，",
                " ",
                "",
            ],
        )
        chunks = text_splitter.split_documents(load_result.documents)

        embeddings = DashScopeEmbeddings(model=settings.embedding_model)
        Milvus.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=settings.collection_name,
            connection_args=settings.milvus_connection_args,
            index_params={
                "index_type": "IVF_FLAT",
                "metric_type": "IP",
                "params": {"nlist": 1024},
            },
            drop_old=drop_old,
        )

        get_rag_service().invalidate_cache()

        return {
            "success": True,
            "message": "向量库重建完成",
            "folder_path": target_folder,
            "documents_count": len(load_result.documents),
            "chunks_count": len(chunks),
            "parsed_files": load_result.parsed_files,
            "failed_files": load_result.failed_files,
            "collection_name": settings.collection_name,
        }


def get_kb_service() -> KnowledgeBaseService:
    return KnowledgeBaseService()
