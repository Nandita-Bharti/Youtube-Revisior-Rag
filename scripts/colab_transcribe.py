"""Run this in Google Colab on a T4 GPU (paste into cells).

Expects the audio files in  My Drive/yt-audio/<video_id>.m4a
Writes one JSON per video to My Drive/yt-transcripts/<video_id>.json, in the format
ytrag reads from ~/.ytrag/transcripts/. Finished videos are skipped, so it is safe to re-run
after a disconnect.
"""

# ---- Cell A: GPU libraries (Colab's CUDA 13 image lacks the CUDA 12 libs faster-whisper needs)
# !pip -q install nvidia-cublas-cu12 nvidia-cudnn-cu12 faster-whisper yt-dlp
# import ctypes, glob, site
# for sp in site.getsitepackages():
#     for pat in ("cublas/lib/libcublasLt.so.12", "cublas/lib/libcublas.so.12", "cudnn/lib/libcudnn.so.9"):
#         for p in glob.glob(f"{sp}/nvidia/{pat}"):
#             ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)

# ---- Cell B: transcribe everything
from google.colab import drive
drive.mount("/content/drive")

import json, os, subprocess, tempfile, time
import numpy as np
import yt_dlp
from pathlib import Path
from faster_whisper import WhisperModel

AUDIO_DIR = Path("/content/drive/MyDrive/yt-audio")
OUT_DIR = Path("/content/drive/MyDrive/yt-transcripts")
OUT_DIR.mkdir(exist_ok=True)
PLAYLIST = "https://www.youtube.com/watch?v=dyG4JBKh6tA&list=PLbJhGqY-mq456qk4wPJEjFq84nOykWtJ5"

# titles + durations, so citations show real lecture names
meta = {}
try:
    with yt_dlp.YoutubeDL({"extract_flat": "in_playlist", "quiet": True}) as y:
        for e in y.extract_info(PLAYLIST, download=False)["entries"]:
            if e:
                meta[e["id"]] = (e.get("title") or e["id"], int(e.get("duration") or 0))
except Exception as e:
    print("could not fetch titles, using video ids:", e)

model = WhisperModel("large-v3", device="cuda", compute_type="float16")


def load_audio(path):
    # decode with ffmpeg ourselves: Colab's 'av' package breaks faster-whisper's own decoder
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "f32le",
                          "-ac", "1", "-ar", "16000", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


exts = {".m4a", ".webm", ".mp4", ".opus", ".mp3", ".wav"}
files = [f for f in sorted(AUDIO_DIR.iterdir()) if f.suffix.lower() in exts]
failed = []
for n, f in enumerate(files, 1):
    vid = f.stem
    out = OUT_DIR / f"{vid}.json"
    if out.exists():
        print(f"[{n}/{len(files)}] skip (done): {vid}")
        continue
    try:
        t0 = time.time()
        audio = load_audio(f)
        title, dur = meta.get(vid, (vid, 0))
        dur = dur or int(len(audio) / 16000)
        # language="en": Romanised/English output matches how students type queries.
        # condition_on_previous_text=False + vad_filter=True suppress loop hallucinations.
        segs, _ = model.transcribe(audio, language="en", condition_on_previous_text=False, vad_filter=True)
        segments = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs]
        payload = {"video_id": vid, "title": title, "duration": dur, "language": "en",
                   "model": "faster-whisper large-v3", "segments": segments}
        fd, tmp = tempfile.mkstemp(dir=OUT_DIR, suffix=".tmp")   # atomic write
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp, out)
        last = segments[-1]["end"] if segments else 0
        print(f"[{n}/{len(files)}] {title[:55]} | {len(segments)} segs | ends {last/60:.0f}/{dur/60:.0f} min | {time.time()-t0:.0f}s")
    except Exception as e:
        failed.append(vid)
        print(f"[{n}/{len(files)}] FAILED {vid}: {e}")

print("\nDONE. transcripts:", len(list(OUT_DIR.glob('*.json'))), "| failed:", failed)