import json
from typing import Iterator, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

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


def _sse_stream(body: AskRequest) -> Iterator[str]:
    try:
        for event in get_rag_service().ask_stream(body.question, top_k=body.top_k):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
    except ValueError as e:
        yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'message': f'问答失败：{e}'}, ensure_ascii=False)}\n\n"


@router.post("/ask/stream", summary="RAG 自然语言问答（流式 SSE）")
def ask_question_stream(body: AskRequest) -> StreamingResponse:
    return StreamingResponse(
        _sse_stream(body),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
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
