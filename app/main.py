from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from app.index import VectorIndex
from app.keyword import KeywordSearcher

load_dotenv()

INDEX_PATH = Path(os.getenv("INDEX_PATH", "storage/index.npz"))
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


class AppState:
    vector_index: VectorIndex | None = None
    keyword_searcher: KeywordSearcher | None = None
    load_error: str | None = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        idx = VectorIndex.load(INDEX_PATH)
        state.vector_index = idx
        state.keyword_searcher = KeywordSearcher(idx.chunks)
        state.load_error = None
    except FileNotFoundError:
        state.vector_index = None
        state.keyword_searcher = None
        state.load_error = (
            "Індекс бази знань ще не побудовано. "
            "Виконайте у терміналі команду: python ingest.py "
            "та перезапустіть сервер."
        )
    except Exception as exc:
        state.vector_index = None
        state.keyword_searcher = None
        state.load_error = f"Помилка завантаження індексу: {exc}"
    yield


app = FastAPI(title="База знань «Сузірʼя»", lifespan=lifespan)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/", response_class=HTMLResponse)
async def home(
    request: Request,
    q: str = Query(default="", description="Пошуковий запит"),
    top_k: int = Query(default=5, ge=1, le=20),
    min_score: float = Query(default=0.0, ge=-1.0, le=1.0),
    category: str = Query(default=""),
    product: str = Query(default=""),
    audience: str = Query(default=""),
    status: str = Query(default=""),
):
    filters = {
        "category": category or None,
        "product": product or None,
        "audience": audience or None,
        "status": status or None,
    }

    vector_results = []
    keyword_results = []
    filter_options = {"category": [], "product": [], "audience": [], "status": []}

    if state.vector_index is not None and state.keyword_searcher is not None:
        filter_options = state.vector_index.get_filter_options()
        if q.strip():
            vector_results = state.vector_index.search(
                query=q,
                top_k=top_k,
                min_score=min_score,
                filters=filters,
            )
            keyword_results = state.keyword_searcher.search(
                query=q,
                top_k=top_k,
                filters=filters,
            )

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "index_ready": state.vector_index is not None,
            "load_error": state.load_error,
            "chunks_count": len(state.vector_index.chunks) if state.vector_index else 0,
            "q": q,
            "top_k": top_k,
            "min_score": min_score,
            "selected_filters": {
                "category": category,
                "product": product,
                "audience": audience,
                "status": status,
            },
            "filter_options": filter_options,
            "vector_results": vector_results,
            "keyword_results": keyword_results,
        },
    )


@app.get("/api/search")
async def api_search(
    q: str = Query(..., min_length=1),
    top_k: int = Query(default=5, ge=1, le=20),
    min_score: float = Query(default=0.0, ge=-1.0, le=1.0),
    category: str | None = Query(default=None),
    product: str | None = Query(default=None),
    audience: str | None = Query(default=None),
    status: str | None = Query(default=None),
):
    if state.vector_index is None or state.keyword_searcher is None:
        return JSONResponse(
            status_code=503,
            content={"detail": state.load_error or "Індекс не завантажено."},
        )

    filters = {
        "category": category,
        "product": product,
        "audience": audience,
        "status": status,
    }

    vec_hits = state.vector_index.search(q, top_k=top_k, min_score=min_score, filters=filters)
    kw_hits = state.keyword_searcher.search(q, top_k=top_k, filters=filters)

    return {
        "query": q,
        "filters": filters,
        "top_k": top_k,
        "min_score": min_score,
        "vector_results": [asdict(h) for h in vec_hits],
        "keyword_results": [asdict(h) for h in kw_hits],
    }