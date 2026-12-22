from __future__ import annotations

from .config import CHROMA_DIR, COLLECTION, TOP_K
from .embed import get_embedder
from .models import Chunk

_client = None


def _chroma():
    global _client
    if _client is None:
        import chromadb
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


def collection_name() -> str:
    # dim in the name: switching embedders never hits a dimension-mismatch error
    return f"{COLLECTION}_{get_embedder().dim}"


def get_collection():
    return _chroma().get_or_create_collection(collection_name(), metadata={"hnsw:space": "cosine"})


def reset_collection() -> None:
    try:
        _chroma().delete_collection(collection_name())
    except Exception:
        pass


def upsert_chunks(chunks: list[Chunk]) -> None:
    if not chunks:
        return
    col, emb = get_collection(), get_embedder()
    for i in range(0, len(chunks), 500):
        batch = chunks[i:i + 500]
        # skip chunks already indexed: saves API quota on re-runs
        have = set(col.get(ids=[c.chunk_id for c in batch])["ids"])
        batch = [c for c in batch if c.chunk_id not in have]
        if not batch:
            continue
        col.upsert(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[c.metadata() for c in batch],
            embeddings=emb.embed_documents([c.embed_text for c in batch]),
        )


def search(query: str, top_k: int = TOP_K, video_id: str | None = None) -> list[tuple[Chunk, float]]:
    col = get_collection()
    if col.count() == 0:
        return []
    res = col.query(
        query_embeddings=[get_embedder().embed_query(query)],
        n_results=min(top_k, col.count()),
        where={"video_id": video_id} if video_id else None,
        include=["documents", "metadatas", "distances"],
    )
    return [(Chunk.from_chroma(i, d, m), float(dist))
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                     res["metadatas"][0], res["distances"][0])]


def stats() -> dict:
    col = get_collection()
    metas = col.get(include=["metadatas"])["metadatas"] or []
    return {"collection": col.name, "chunks": col.count(),
            "videos": len({m["video_id"] for m in metas})}
