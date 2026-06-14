from typing import List

from fastapi import APIRouter, HTTPException

from app.schemas import AskRequest, AskResponse, RetrieveRequest, RetrieveResponse, SourceItem
from app.services.rag_service import get_rag_service

router = APIRouter(prefix="/api/chat", tags=["问答"])


def _to_source_items(sources: list) -> List[SourceItem]:
    return [SourceItem(**item) for item in sources]


@router.post("/ask", response_model=AskResponse, summary="RAG 自然语言问答")
def ask_question(body: AskRequest) -> AskResponse:
    try:
        result = get_rag_service().ask(body.question, top_k=body.top_k)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"问答失败：{e}") from e

    return AskResponse(
        question=result["question"],
        answer=result["answer"],
        sources=_to_source_items(result["sources"]),
    )


@router.post("/retrieve", response_model=RetrieveResponse, summary="仅向量检索（不调用大模型）")
def retrieve_documents(body: RetrieveRequest) -> RetrieveResponse:
    try:
        sources = get_rag_service().retrieve(body.question, top_k=body.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"检索失败：{e}") from e

    return RetrieveResponse(
        question=body.question,
        sources=_to_source_items(sources),
    )
