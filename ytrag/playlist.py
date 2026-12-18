from pathlib import Path

from .config import AUDIO_DIR
from .models import Video


def list_playlist(playlist_url: str) -> list[Video]:
    """Works for a playlist URL or a single-video URL."""
    import yt_dlp
    opts = {"extract_flat": "in_playlist", "quiet": True, "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(playlist_url, download=False)
    if not info.get("entries"):  # single video
        return [Video(info["id"], info.get("title") or info["id"], int(info.get("duration") or 0))]
    return [
        Video(video_id=e["id"], title=e.get("title") or e["id"], duration=int(e.get("duration") or 0))
        for e in info["entries"] if e and e.get("id")
    ]


def download_audio(video: Video, force: bool = False) -> Path:
    """-> ~/.ytrag/audio/<id>.wav (16 kHz mono, what Whisper wants)."""
    import yt_dlp
    out = AUDIO_DIR / f"{video.video_id}.wav"
    if out.exists() and not force:
        return out
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(AUDIO_DIR / f"{video.video_id}.%(ext)s"),
        "quiet": True, "no_warnings": True,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
        "postprocessor_args": ["-ar", "16000", "-ac", "1"],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([video.url])
    return out
