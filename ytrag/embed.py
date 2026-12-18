from __future__ import annotations
import math
import time
from functools import lru_cache
from typing import Protocol

from .config import (EMBED_BACKEND, EMBED_MODEL, QUERY_PREFIX, GEMINI_API_KEY,
                     GEMINI_EMBED_MODEL, GEMINI_EMBED_DIM)


class Embedder(Protocol):
    dim: int
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class LocalEmbedder:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBED_MODEL)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts):
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=False).tolist()

    def embed_query(self, text):
        return self.model.encode([QUERY_PREFIX + text], normalize_embeddings=True)[0].tolist()


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class GeminiEmbedder:
    def __init__(self):
        from google import genai
        from google.genai import types
        self._types = types
        self.client = genai.Client(api_key=GEMINI_API_KEY or None)
        self.dim = GEMINI_EMBED_DIM

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 64):
            batch = texts[i:i + 64]
            for attempt in range(5):  # free tier rate-limits; back off and retry
                try:
                    res = self.client.models.embed_content(
                        model=GEMINI_EMBED_MODEL, contents=batch,
                        config=self._types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim))
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(2 ** attempt * 2)
            # truncated (MRL) dims are not unit-length -> normalise
            out.extend(_unit(list(e.values)) for e in res.embeddings)
        return out

    # wrong task_type = silently worse results, so keep these two distinct
    def embed_documents(self, texts):
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text):
        return self._embed([text], "RETRIEVAL_QUERY")[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return GeminiEmbedder() if EMBED_BACKEND == "gemini" else LocalEmbedder()
