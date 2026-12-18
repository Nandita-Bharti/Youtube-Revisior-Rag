# YT Revisor RAG

Ask a question in Hinglish/English -> grounded answer + links that jump to the exact second in your lecture.

## Setup
```bash
brew install ffmpeg
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-local.txt && pip install -e .
export GEMINI_API_KEY=...        # from aistudio.google.com
```

## Phase 0 - one video, end to end (do not skip)
```bash
ytrag langtest "https://www.youtube.com/watch?v=VIDEO_ID"   # compare language=en vs hi on 3 minutes
export YTRAG_WHISPER_LANG=en                                 # whichever kept the technical terms clean
ytrag ingest -p "https://www.youtube.com/watch?v=VIDEO_ID"
ytrag ask "memoization kya hota hai?"                        # click the link, confirm it lands right
```

## Phase 1 - full playlist
```bash
ytrag ingest -p "https://www.youtube.com/playlist?list=PLAYLIST_ID"   # re-run freely; cached + idempotent
```

## Phase 2 - eval
Fill `eval/golden.json` (15-20 questions, plus a few `expect_refusal` ones), then `ytrag eval`.
Tune `YTRAG_MAX_DISTANCE`, `YTRAG_CHUNK_SECONDS` against that number, not vibes. After changing chunk params: `ytrag reindex`.

## Phase 3 - web UI
```bash
ytrag serve      # http://127.0.0.1:8000
```

## Phase 4 - deploy
```bash
export YTRAG_EMBED=gemini && ytrag reindex     # re-embed cached transcripts, no re-transcription
```
Deploy with `pip install -r requirements.txt`, start command `uvicorn api.main:app --host 0.0.0.0 --port $PORT`,
persist `~/.ytrag/chroma` (set `YTRAG_ROOT` to the volume path), set `GEMINI_API_KEY`.
