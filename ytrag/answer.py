"""retrieve -> grounded answer + citations. Refuses (without calling the LLM) when retrieval is junk."""
from __future__ import annotations
import json
import os
import re
import time
import urllib.request

from .config import (LLM_BACKEND, GEMINI_LLM_MODEL, ANTHROPIC_MODEL, OLLAMA_MODEL,
                     GEMINI_API_KEY, TOP_K, MAX_DISTANCE, INSTRUCTOR)
from .index import search

REFUSAL = "Ye topic in lectures me cover nahi hua."

# If the main model is overloaded or the name is wrong, try these in order.
FALLBACK_MODELS = [m.strip() for m in os.getenv(
    "YTRAG_GEMINI_FALLBACKS", "gemini-3.7-flash,gemini-2.5-flash").split(",") if m.strip()]

PROMPT = """You are answering using ONLY the transcript excerpts below, which come from
{who}'s DSA lectures. The transcripts are auto-generated and may contain
minor errors - read past obvious mis-transcriptions of technical terms.

Rules:
- Answer only from the excerpts. If they don't cover it, say exactly:
  "{refusal}"
- Cite with [1], [2] inline.
- Match the language of the question (Hinglish question -> Hinglish answer).
- 4-6 sentences max.

EXCERPTS
{excerpts}

QUESTION: {question}"""


def _gemini_stream(prompt: str):
    from google import genai
    from google.genai import errors, types
    client = genai.Client(api_key=GEMINI_API_KEY or None)
    cfg = types.GenerateContentConfig(temperature=0.2)
    models = [GEMINI_LLM_MODEL] + [m for m in FALLBACK_MODELS if m != GEMINI_LLM_MODEL]
    last: Exception | None = None
    for model in models:
        for attempt in range(3):
            started = False
            try:
                for chunk in client.models.generate_content_stream(model=model, contents=prompt, config=cfg):
                    if chunk.text:
                        started = True
                        yield chunk.text
                if started:
                    return
                raise RuntimeError("model returned an empty answer")
            except (errors.ServerError, errors.ClientError) as e:
                if started:          # failed halfway through an answer: can't restart cleanly
                    raise
                last = e
                code = getattr(e, "code", None)
                if code == 404:      # unknown model name -> go to the next model
                    print(f"[{model}] not found, trying next model")
                    break
                if code not in (429, 500, 503, 504):
                    raise
                print(f"[{model}] busy ({code}), retry {attempt + 1}/3")
                time.sleep(4 * (attempt + 1))
        else:
            print(f"[{model}] still busy, trying next model")
    raise last if last else RuntimeError("no Gemini model available")


def _llm_stream(prompt: str):
    if LLM_BACKEND == "anthropic":
        import anthropic
        with anthropic.Anthropic().messages.stream(
                model=ANTHROPIC_MODEL, max_tokens=600, temperature=0.2,
                messages=[{"role": "user", "content": prompt}]) as s:
            yield from s.text_stream
        return
    if LLM_BACKEND == "ollama":
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=json.dumps({"model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
                             "options": {"temperature": 0.2}}).encode(),
            headers={"Content-Type": "application/json"})
        yield json.loads(urllib.request.urlopen(req, timeout=120).read())["response"]
        return
    yield from _gemini_stream(prompt)


def _refuse() -> dict:
    return {"answer": REFUSAL, "citations": [], "grounded": False}


def answer(question: str, top_k: int = TOP_K, on_token=None) -> dict:
    """on_token(str): called with each piece of the answer as it streams (CLI).
    Without it (web API, eval) the answer is returned whole, with citations renumbered 1..k."""
    # Guard: drop weak matches. If nothing survives, never call the LLM -
    # it knows DSA and would happily attach your timestamps to its own knowledge.
    hits = [(c, d) for c, d in search(question, top_k) if d <= MAX_DISTANCE]
    if not hits:
        return _refuse()

    excerpts = "\n\n".join(f'[{i}] "{c.video_title}" @ {c.timestamp}\n{c.text}'
                           for i, (c, _) in enumerate(hits, 1))
    prompt = PROMPT.format(who=INSTRUCTOR, refusal=REFUSAL, excerpts=excerpts, question=question)

    parts: list[str] = []
    for tok in _llm_stream(prompt):
        parts.append(tok)
        if on_token:
            on_token(tok)
    text = "".join(parts).strip()
    if REFUSAL.lower() in text.lower():
        return _refuse()

    # Only cite what the model actually referenced.
    order: list[int] = []
    for m in re.finditer(r"\[(\d+)\]", text):
        n = int(m.group(1))
        if 1 <= n <= len(hits) and n not in order:
            order.append(n)
    if not order:
        order = [1]
    if on_token:
        # text is already on screen, so keep the model's own numbers
        labels = {old: old for old in order}
    else:
        labels = {old: new for new, old in enumerate(order, 1)}
        text = re.sub(r"\[(\d+)\]",
                      lambda m: f"[{labels[int(m.group(1))]}]" if int(m.group(1)) in labels else "", text)
    citations = []
    for old in order:
        c = hits[old - 1][0]
        citations.append({"n": labels[old], "title": c.video_title, "timestamp": c.timestamp,
                          "url": c.url, "start_sec": c.seek_sec, "video_id": c.video_id})
    return {"answer": text, "citations": citations, "grounded": True}