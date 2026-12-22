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
        BATCH = 40  # free tier allows ~100 texts per minute
        for i in range(0, len(texts), BATCH):
            batch = texts[i:i + BATCH]
            for attempt in range(8):
                try:
                    res = self.client.models.embed_content(
                        model=GEMINI_EMBED_MODEL, contents=batch,
                        config=self._types.EmbedContentConfig(
                            task_type=task, output_dimensionality=self.dim))
                    break
                except Exception as e:
                    if attempt == 7:
                        raise
                    limited = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
                    time.sleep(20 if limited else 2 ** attempt)
            # truncated dims are not unit-length -> normalise
            out.extend(_unit(list(v.values)) for v in res.embeddings)
            if i + BATCH < len(texts):
                time.sleep(30)  # stay under the per-minute limit
        return out

    # wrong task_type = silently worse results, so keep these two distinct
    def embed_documents(self, texts):
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text):
        return self._embed([text], "RETRIEVAL_QUERY")[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return GeminiEmbedder() if EMBED_BACKEND == "gemini" else LocalEmbedder()