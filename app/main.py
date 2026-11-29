from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import settings
from app.rag import DenseIndex, answer_with_groq


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.index = DenseIndex.load_or_build(
        settings.pdf_path, settings.index_path, settings.embedding_model
    )
    yield


app = FastAPI(title="ISO 27001 Dense Vector RAG", version="1.0.0", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=8)


class Source(BaseModel):
    page: int
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]


def get_index(request: Request) -> DenseIndex:
    return request.app.state.index


@app.get("/health")
def health(index: DenseIndex = Depends(get_index)):
    return {"status": "ok", "approach": "dense vectors", "chunks": len(index.chunks)}


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest, index: DenseIndex = Depends(get_index)):
    passages = index.search(payload.query, payload.top_k)
    if not passages:
        raise HTTPException(status_code=404, detail="No matching passage found")
    try:
        answer = answer_with_groq(payload.query, passages, settings.api_key, settings.model)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"answer": answer, "sources": passages}
