"""Segment[] -> Chunk[] in the TIME domain. Never use a text splitter: it destroys timestamps."""
import math
import re
from collections import Counter

from .config import CHUNK_SECONDS, CHUNK_OVERLAP_SECONDS, MIN_CHUNK_WORDS
from .models import Chunk, Segment, Video


def _norm(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def _is_loop(window: list[Segment], body: str) -> bool:
    """Whisper repeats a phrase on silence/music. Such chunks match everything and say nothing."""
    if len(window) >= 3:
        top = Counter(_norm(s.text) for s in window).most_common(1)[0][1]
        if top / len(window) > 0.6:
            return True
    sents = [_norm(x) for x in re.split(r"[.!?।]+", body) if _norm(x)]
    if len(sents) >= 4:
        top = Counter(sents).most_common(1)[0][1]
        if top / len(sents) > 0.6:
            return True
    return False


def chunk_segments(video: Video, segments: list[Segment]) -> list[Chunk]:
    segs = [s for s in segments if s.text and s.text.strip()]
    n, i = len(segs), 0
    chunks: dict[str, Chunk] = {}
    while i < n:
        w0 = segs[i].start
        last = i
        while last < n - 1 and segs[last].end - w0 < CHUNK_SECONDS:
            last += 1
        window = segs[i:last + 1]
        body = " ".join(s.text.strip() for s in window)
        if len(body.split()) >= MIN_CHUNK_WORDS and not _is_loop(window, body):
            start = int(window[0].start)
            cid = f"{video.video_id}:{start}"
            chunks.setdefault(cid, Chunk(cid, video.video_id, video.title, start,
                                         int(math.ceil(window[-1].end)), body))
        if last >= n - 1:
            break
        # next window starts ~OVERLAP before this one ended, snapped back to a segment boundary
        target = segs[last].end - CHUNK_OVERLAP_SECONDS
        k = last
        while k > i + 1 and segs[k].start > target:
            k -= 1
        i = max(k, i + 1)
    return list(chunks.values())
