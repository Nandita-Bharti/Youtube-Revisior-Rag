from __future__ import annotations
from dataclasses import dataclass

from .config import SEEK_LEAD_SECONDS


def fmt_ts(sec: int) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


@dataclass
class Video:
    video_id: str
    title: str
    duration: int = 0

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


@dataclass
class Segment:  # raw Whisper output
    start: float
    end: float
    text: str


@dataclass
class Chunk:  # what actually gets embedded
    chunk_id: str
    video_id: str
    video_title: str
    start_sec: int
    end_sec: int
    text: str

    @property
    def seek_sec(self) -> int:
        """Where the link lands: a few seconds before the chunk starts."""
        return max(0, self.start_sec - SEEK_LEAD_SECONDS)

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}&t={self.seek_sec}s"

    @property
    def timestamp(self) -> str:
        return fmt_ts(self.seek_sec)

    @property
    def embed_text(self) -> str:
        # Title prefix: a chunk from minute 34 rarely restates its own topic.
        return f"{self.video_title}\n\n{self.text}"

    def metadata(self) -> dict:
        # Chroma metadata: str/int/float/bool only. No None, no lists.
        return {
            "video_id": str(self.video_id),
            "video_title": str(self.video_title or ""),
            "start_sec": int(self.start_sec),
            "end_sec": int(self.end_sec),
        }

    @classmethod
    def from_chroma(cls, chunk_id: str, doc: str, meta: dict) -> "Chunk":
        return cls(chunk_id, meta["video_id"], meta.get("video_title", ""),
                   int(meta["start_sec"]), int(meta["end_sec"]), doc)
