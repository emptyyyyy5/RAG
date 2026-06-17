import os
from functools import lru_cache
from typing import Any, Dict, Iterator, List, Optional

from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Milvus
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from app.config import get_settings

RAG_TEMPLATE = """你是一个专业的金融制度顾问。请严格根据以下提供的制度条文回答用户问题。
要求：
1. 回答必须准确、简洁，不得编造信息。
2. 在回答中注明引用的制度文件名称或条文出处。
3. 如果提供的条文中没有相关信息，请明确告知用户"当前知识库中未找到相关内容"。

【制度条文】
{context}

【用户问题】
{question}

【回答】"""


class RAGService:
    def __init__(self) -> None:
        self._vector_store: Optional[Milvus] = None

    def invalidate_cache(self) -> None:
        self._vector_store = None

    def _get_embeddings(self) -> DashScopeEmbeddings:
        settings = get_settings()
        return DashScopeEmbeddings(model=settings.embedding_model)

    def get_vector_store(self) -> Milvus:
        if self._vector_store is None:
            settings = get_settings()
            self._vector_store = Milvus(
                embedding_function=self._get_embeddings(),
                collection_name=settings.collection_name,
                connection_args=settings.milvus_connection_args,
            )
        return self._vector_store

    @staticmethod
    def format_docs(docs: List[Document]) -> str:
        formatted = []
        for doc in docs:
            source = doc.metadata.get("source", "未知文件")
            file_name = doc.metadata.get("file_name") or os.path.basename(source)
            formatted.append(f"[文件：{file_name}]\n{doc.page_content}")
        return "\n\n".join(formatted)

    @staticmethod
    def docs_to_sources(docs: List[Document]) -> List[Dict[str, Any]]:
        sources = []
        for doc in docs:
            source = doc.metadata.get("source", "未知文件")
            file_name = doc.metadata.get("file_name") or os.path.basename(source)
            sources.append(
                {
                    "file_name": file_name,
                    "source": source,
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                }
            )
        return sources

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        settings = get_settings()
        k = top_k or settings.default_top_k
        retriever = self.get_vector_store().as_retriever(search_kwargs={"k": k})
        docs = retriever.invoke(question)
        return self.docs_to_sources(docs)

    def ask(self, question: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        settings = get_settings()
        if not settings.dashscope_api_key:
            raise ValueError("未配置 DASHSCOPE_API_KEY，请在环境变量或 .env 中设置")

        k = top_k or settings.default_top_k
        vector_store = self.get_vector_store()
        retriever = vector_store.as_retriever(search_kwargs={"k": k})
        source_docs = retriever.invoke(question)

        prompt = ChatPromptTemplate.from_template(RAG_TEMPLATE)
        llm = ChatTongyi(
            model=settings.qwen_model,
            model_kwargs={"enable_thinking": False},
        )

        chain = prompt | llm | StrOutputParser()
        answer = chain.invoke(
            {"context": self.format_docs(source_docs), "question": question}
        )

        return {
            "question": question,
            "answer": answer,
            "sources": self.docs_to_sources(source_docs),
        }

    def ask_stream(
        self, question: str, top_k: Optional[int] = None
    ) -> Iterator[Dict[str, Any]]:
        settings = get_settings()
        if not settings.dashscope_api_key:
            raise ValueError("未配置 DASHSCOPE_API_KEY，请在环境变量或 .env 中设置")

        k = top_k or settings.default_top_k
        vector_store = self.get_vector_store()
        retriever = vector_store.as_retriever(search_kwargs={"k": k})
        source_docs = retriever.invoke(question)

        yield {"type": "sources", "sources": self.docs_to_sources(source_docs)}

        prompt = ChatPromptTemplate.from_template(RAG_TEMPLATE)
        llm = ChatTongyi(
            model=settings.qwen_model,
            streaming=True,
            model_kwargs={"enable_thinking": False},
        )

        chain = prompt | llm | StrOutputParser()
        for chunk in chain.stream(
            {"context": self.format_docs(source_docs), "question": question}
        ):
            if chunk:
                yield {"type": "token", "content": chunk}


@lru_cache
def get_rag_service() -> RAGService:
    return RAGService()
