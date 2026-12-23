# YT Revisor RAG

Ask a question in Hinglish or English about a YouTube lecture series and get a short answer grounded in what the teacher actually said, plus **links that open the video at the exact second where it was explained.**

```
> ytrag ask "memoization aur tabulation ka difference kya hai?"

Memoization recursion ka ek form hai jisme overlapping subproblems ke answers store kiye
jate hain, jabki tabulation ek iterative method hai jisme loops se same logic solve hota
hai [2], [3]. ...

Sources
  [2] DP in 15 Days Episode 06 : No One Has Explained Tabulation Like This @ 2:52
      https://www.youtube.com/watch?v=yEwnsPI_tUY&t=172s
  [3] ...

> ytrag ask "React hooks kaise kaam karte hain?"
Ye topic in lectures me cover nahi hua.
```

<!-- Add a screen recording / GIF here: a question, the answer streaming in, a source link opening the video at the right moment, then an out-of-scope question being refused. -->

The point is **timestamp-level retrieval**: most RAG demos return a blob of text; this returns a place in a video.

## What it indexes

16 lectures of a Dynamic Programming playlist (about 7 hours of audio), split into 439 searchable chunks of roughly 75 seconds each. The playlist is *DP in 15 Days* by Padho with Pratyush. Audio and transcripts are **not** included in this repo; they belong to the creator. Point it at any playlist you have the right to use.

## How it works

```
playlist URL
   |  yt-dlp                       list videos, download audio (on a laptop)
   v
audio  --faster-whisper large-v3-->  transcript JSON  (cached; the expensive artifact)
                                        |  time-window chunking (75s, 15s overlap)
                                        v
                               chunks + metadata  --Gemini embeddings-->  ChromaDB
                                                                              |
question --> embed --> top-k search --> distance guard --> Gemini (streamed) --> answer
                                             |                                    + citations
                                  nothing close enough? refuse, don't call the LLM
```

## Design decisions worth knowing

- **Chunking happens in the time domain, not on text.** Generic text splitters work on a concatenated string and throw away timestamps. Here chunks are built from Whisper's segment list, so every chunk keeps a real start and end second. No segment is ever split.
- **Links land 5 seconds early.** The chunk that contains the answer usually starts explaining just before it.
- **The video title is prepended to each chunk before embedding.** A chunk from minute 34 rarely restates its own topic, and this improves retrieval cheaply.
- **A retrieval guard prevents fake answers.** The LLM knows DSA well enough to answer from its own memory and attach your timestamps to it, so the link would not match the claim. If no chunk is within the distance threshold, the system refuses *without calling the LLM at all*. Only citations the model actually used are shown.
- **Transcripts are cached and writes are atomic.** Transcription is the only slow step, so each transcript is saved as JSON via temp file plus `os.replace` and never redone. Everything downstream (`reindex`) rebuilds from those files in minutes, so changing chunk size or embedding model is cheap.
- **Everything is idempotent.** Chunk IDs are `video_id:start_second`, writes are upserts, already-indexed chunks are skipped to save API quota, and one failing video logs and continues instead of killing a long run.
- **The collection name includes the embedding dimension,** so switching embedding models never collides with an existing index.
- **Whisper loop hallucinations are filtered.** Repeated-phrase chunks (from silence or music) match everything and say nothing, so they are dropped.
- **Answers stream** token by token, with retries and automatic fallback to other Gemini models when one is overloaded.

## Setup (Windows, no GPU needed locally)

Transcription needs a GPU, so it runs once on a free Colab/Kaggle T4. Everything else runs on a laptop.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
setx GEMINI_API_KEY "your-key"      # then reopen the terminal
setx YTRAG_EMBED "gemini"
```

1. **Download audio locally** (YouTube blocks Colab's servers):
   `yt-dlp --remote-components ejs:github -f "bestaudio[ext=m4a]/bestaudio" -o "yt-audio/%(id)s.%(ext)s" "<playlist-url>"`
2. **Transcribe on Colab:** upload `yt-audio/` to Google Drive and run `scripts/colab_transcribe.py` on a T4. It writes one JSON per video.
3. **Bring the JSONs back** to `~/.ytrag/transcripts/`.
4. **Index and ask:**
   ```powershell
   ytrag ingest -p "<playlist-url>" --skip-transcribe
   ytrag stats
   ytrag ask "your question"
   ```

Other commands: `ytrag reindex` (rebuild the index from cached transcripts), `ytrag eval` (golden-set hit rate), `ytrag serve` (web UI with an embedded YouTube player that seeks in place).

## Tuning knobs

All in `ytrag/config.py`, overridable with `YTRAG_*` environment variables: chunk length and overlap, top-k, `MAX_DISTANCE` (the refusal threshold), the Gemini answer and fallback models, and the embedding backend.

## Known limitations

- Transcripts were produced with Whisper's `en` setting, which writes Romanised/English text, so Hindi speech is effectively translated. That keeps technical terms clean and matches how students type queries; the timestamps are unaffected.
- Automatic transcripts contain errors, and the answer prompt tells the model to read past them.
- The Gemini free tier is rate-limited (embedding calls per minute), so indexing a large playlist is deliberately paced, and answers occasionally pause while a model is busy.
- Retrieval quality has been checked by hand on sample questions. A labelled golden set (`eval/golden.json`) and `ytrag eval` are included, but no hit-rate figure is claimed here until it has been run.

## Project layout

```
ytrag/        playlist, transcribe, chunk, embed, index, answer, evaluate, cli
api/          FastAPI app + single-page UI (YouTube IFrame player, seekTo)
eval/         golden-set template
scripts/      Colab transcription script
```