from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routers import chat, kb


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if not settings.dashscope_api_key:
        print("警告：未配置 DASHSCOPE_API_KEY，问答与向量化接口将不可用")
    yield


app = FastAPI(
    title="金融制度 RAG 问答 API",
    description="基于通义千问 + Milvus 的知识库构建与问答接口",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(kb.router)
app.include_router(chat.router)


@app.get("/health", tags=["系统"])
def health_check():
    return {"status": "ok"}


@app.get("/", tags=["系统"])
def root():
    return {
        "message": "金融制度 RAG API",
        "docs": "/docs",
        "endpoints": {
            "health": "GET /health",
            "kb_rebuild": "POST /api/kb/rebuild",
            "kb_upload": "POST /api/kb/upload",
            "kb_status": "GET /api/kb/status",
            "chat_ask": "POST /api/chat/ask",
            "chat_retrieve": "POST /api/chat/retrieve",
        },
    }
