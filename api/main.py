import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ytrag.answer import answer
from ytrag.embed import get_embedder

STATIC = Path(__file__).parent / "static"
RATE_LIMIT, WINDOW = 10, 60  # requests per IP per minute
_hits: dict[str, deque] = defaultdict(deque)


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_embedder()  # warm up so the first question isn't slow
    yield


app = FastAPI(title="YT Lecture RAG", lifespan=lifespan)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=300)


def _ip(req: Request) -> str:
    fwd = req.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (req.client.host if req.client else "unknown")


@app.post("/ask")
def ask(body: Ask, request: Request):  # sync def -> runs in a threadpool, doesn't block the loop
    q, now = _hits[_ip(request)], time.time()
    while q and now - q[0] > WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(429, "Too many questions. Wait a minute and try again.")
    q.append(now)
    return answer(body.question.strip())


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
