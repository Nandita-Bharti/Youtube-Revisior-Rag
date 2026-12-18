"""audio -> Segment[]. The transcript JSON is the expensive artifact: cache first, always."""
import json
import os
import tempfile
from pathlib import Path

from .config import (TRANSCRIPT_DIR, WHISPER_BACKEND, WHISPER_MODEL,
                     FASTER_WHISPER_MODEL, WHISPER_LANG)
from .models import Segment, Video


def transcript_path(video_id: str) -> Path:
    return TRANSCRIPT_DIR / f"{video_id}.json"


def load_transcript(path: Path) -> tuple[Video, list[Segment]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    video = Video(d["video_id"], d.get("title") or d["video_id"], int(d.get("duration") or 0))
    return video, [Segment(s["start"], s["end"], s["text"]) for s in d["segments"]]


def _write_atomic(path: Path, payload: dict) -> None:
    # temp file + os.replace: Ctrl-C mid-write can't leave a corrupt "cached" transcript
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def run_whisper(audio_path: Path, lang: str = WHISPER_LANG) -> list[Segment]:
    if WHISPER_BACKEND == "mlx":
        import mlx_whisper
        r = mlx_whisper.transcribe(
            str(audio_path), path_or_hf_repo=WHISPER_MODEL, language=lang,
            condition_on_previous_text=False,  # cuts most loop hallucinations
            verbose=False,
        )
        return [Segment(s["start"], s["end"], s["text"].strip()) for s in r["segments"]]
    from faster_whisper import WhisperModel
    model = WhisperModel(FASTER_WHISPER_MODEL, compute_type="int8")
    segs, _ = model.transcribe(str(audio_path), language=lang, condition_on_previous_text=False)
    return [Segment(s.start, s.end, s.text.strip()) for s in segs]


def transcribe(video: Video, force: bool = False, cached_only: bool = False) -> list[Segment] | None:
    path = transcript_path(video.video_id)
    if path.exists() and not force:          # <- the most important line in the codebase
        return load_transcript(path)[1]
    if cached_only:
        return None
    from .playlist import download_audio
    audio = download_audio(video)
    segments = run_whisper(audio)
    _write_atomic(path, {
        "video_id": video.video_id, "title": video.title, "duration": video.duration,
        "language": WHISPER_LANG, "model": WHISPER_MODEL if WHISPER_BACKEND == "mlx" else FASTER_WHISPER_MODEL,
        "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in segments],
    })
    audio.unlink(missing_ok=True)            # ~115 MB/hour; only after the transcript is safely written
    return segments
