"""
FastAPI backend for the bilingual RAG Q&A system.
Serves the chat API and static HTML interface.
"""

import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.chat.qa_chain import RAGQAChain


class QueryRequest(BaseModel):
    message: str


class QueryResponse(BaseModel):
    answer: str
    language: str
    has_answer: bool
    num_sources: int
    citations: list


def create_app(qa_chain: RAGQAChain) -> FastAPI:
    """Create and configure the FastAPI application."""

    app = FastAPI(title="Iran Prosperity Project — Document Q&A")

    # Serve the chat UI
    @app.get("/", response_class=HTMLResponse)
    async def serve_ui():
        html_path = Path(__file__).parent / "chat.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    # Chat API endpoint
    @app.post("/api/chat", response_model=QueryResponse)
    async def chat(request: QueryRequest):
        if not request.message or not request.message.strip():
            return QueryResponse(
                answer="Please enter a question.",
                language="en",
                has_answer=False,
                num_sources=0,
                citations=[],
            )

        result = qa_chain.answer(request.message.strip())

        return QueryResponse(
            answer=result["answer"],
            language=result["language"],
            has_answer=result["has_answer"],
            num_sources=result["num_sources"],
            citations=result["citations"],
        )

    # Health check
    @app.get("/api/health")
    async def health():
        return {"status": "ok"}

    return app
