import json
import re
import subprocess
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from .config import AUDIO_DIR, TRANSCRIPT_DIR

app = typer.Typer(add_completion=False, help="YouTube lecture RAG: ask a question, jump to the second.")
console = Console()


@app.command()
def ingest(
    playlist: str = typer.Option(..., "--playlist", "-p", help="Playlist URL (or a single video URL)"),
    limit: int = typer.Option(0, "--limit", help="Only the first N videos (0 = all)"),
    skip_transcribe: bool = typer.Option(False, "--skip-transcribe", help="Only use cached transcripts"),
):
    """download -> transcribe (cached) -> delete wav -> chunk -> upsert. Safe to re-run."""
    from .chunk import chunk_segments
    from .index import upsert_chunks
    from .playlist import list_playlist
    from .transcribe import transcribe

    videos = list_playlist(playlist)
    if limit:
        videos = videos[:limit]
    console.print(f"[bold]{len(videos)}[/bold] videos")
    failures: list[tuple[str, str]] = []
    total_chunks = 0
    with Progress(TextColumn("[cyan]{task.description}"), BarColumn(),
                  TextColumn("{task.completed}/{task.total}"), TimeElapsedColumn(), console=console) as prog:
        task = prog.add_task("starting", total=len(videos))
        for v in videos:
            prog.update(task, description=v.title[:50])
            try:
                segs = transcribe(v, cached_only=skip_transcribe)
                if segs is None:
                    console.print(f"[yellow]skip (no cached transcript):[/yellow] {v.title}")
                else:
                    chunks = chunk_segments(v, segs)
                    upsert_chunks(chunks)
                    total_chunks += len(chunks)
            except Exception as e:  # one bad video must not kill a 3-hour run
                failures.append((v.title, f"{type(e).__name__}: {e}"))
                console.print(f"[red]failed:[/red] {v.title} - {e}")
            prog.advance(task)
    console.print(f"[green]done[/green] - {total_chunks} chunks upserted, {len(failures)} failed")
    for t, e in failures:
        console.print(f"  [red]x[/red] {t}: {e}")


@app.command()
def ask(question: str, k: int = typer.Option(6, "--k")):
    """Ask a question. Streams the answer, then prints clickable timestamp links."""
    from .answer import answer
    printed: list[str] = []

    def show(tok: str) -> None:
        printed.append(tok)
        print(tok, end="", flush=True)

    console.print()
    r = answer(question, k, on_token=show)
    if printed:
        print()
    else:  # refused before the LLM was called
        console.print(Text(r["answer"]))
    if r["citations"]:
        console.print("\n[bold]Sources[/bold]")
        for c in r["citations"]:
            console.print(f"  [{c['n']}] [link={c['url']}]{escape(c['title'])} @ {c['timestamp']}[/link]\n      [dim]{c['url']}[/dim]", highlight=False)
    elif not r["grounded"] and not printed:
        console.print("[dim](nothing in the lectures matched closely enough)[/dim]")


@app.command()
def reindex():
    """Wipe the vector store and rebuild it from cached transcripts. No re-transcription."""
    from .chunk import chunk_segments
    from .index import reset_collection, upsert_chunks
    from .transcribe import load_transcript

    files = sorted(TRANSCRIPT_DIR.glob("*.json"))
    reset_collection()  # old chunk ids go stale when chunk params change
    n = 0
    for f in files:
        v, segs = load_transcript(f)
        chunks = chunk_segments(v, segs)
        upsert_chunks(chunks)
        n += len(chunks)
        console.print(f"  {v.title[:60]}: {len(chunks)} chunks")
    console.print(f"[green]done[/green] - {len(files)} transcripts -> {n} chunks")


@app.command()
def stats():
    """Index and disk stats."""
    from .index import stats as s
    st = s()
    t = Table(show_header=False)
    for k, v in st.items():
        t.add_row(k, str(v))
    t.add_row("transcripts cached", str(len(list(TRANSCRIPT_DIR.glob("*.json")))))
    t.add_row("audio on disk (MB)", str(sum(f.stat().st_size for f in AUDIO_DIR.glob("*.wav")) // 2**20))
    console.print(t)


@app.command("eval")
def eval_cmd(path: str = "eval/golden.json"):
    """Golden-set hit rate@5 + refusal accuracy. Tune MAX_DISTANCE / chunk size against this."""
    from .evaluate import run_eval
    r = run_eval(path)
    console.print(f"hit rate@5: [bold]{r['hit_rate_at_5']}[/bold] (n={r['n']})   refusal accuracy: [bold]{r['refusal_accuracy']}[/bold]")
    for m in r["misses"]:
        console.print(f"  [red]miss[/red] {m['q']}  [dim]{json.dumps({k: v for k, v in m.items() if k != 'q'}, ensure_ascii=False)}[/dim]")


@app.command()
def langtest(
    video: str = typer.Argument(..., help="Video URL or ID"),
    start: int = typer.Option(300, help="Clip start (seconds)"),
    minutes: int = typer.Option(3, help="Clip length"),
):
    """Phase 0 / section 6.0: transcribe the SAME clip with language=en and language=hi, then compare."""
    from .models import Video
    from .playlist import download_audio
    from .transcribe import run_whisper

    m = re.search(r"(?:v=|youtu\.be/)([\w-]{11})", video)
    v = Video(m.group(1) if m else video, "langtest")
    wav = download_audio(v)
    clip = AUDIO_DIR / f"{v.video_id}_clip.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-t", str(minutes * 60),
                    "-i", str(wav), "-c", "copy", str(clip)], check=True)
    for lang in ("en", "hi"):
        console.rule(f"language={lang}")
        console.print(Text(" ".join(s.text for s in run_whisper(clip, lang))))
    console.print("\nPick the one that keeps terms like memoization / adjacency list / time complexity clean,")
    console.print("then export YTRAG_WHISPER_LANG=<that one> before ingesting.")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    """Run the web UI + API (Phase 3)."""
    import uvicorn
    uvicorn.run("api.main:app", host=host, port=port)


if __name__ == "__main__":
    app()
