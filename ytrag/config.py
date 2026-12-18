"""All tunables, env-driven. Nothing else in the codebase reads os.environ."""
from pathlib import Path
import os

ROOT = Path(os.getenv("YTRAG_ROOT", Path.home() / ".ytrag"))
AUDIO_DIR, TRANSCRIPT_DIR, CHROMA_DIR = ROOT / "audio", ROOT / "transcripts", ROOT / "chroma"
for d in (AUDIO_DIR, TRANSCRIPT_DIR, CHROMA_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- transcription -----------------------------------------------------------
WHISPER_BACKEND = os.getenv("YTRAG_WHISPER", "mlx")  # mlx | faster
WHISPER_MODEL = os.getenv("YTRAG_WHISPER_MODEL", "mlx-community/whisper-large-v3-mlx")
FASTER_WHISPER_MODEL = os.getenv("YTRAG_FASTER_MODEL", "large-v3")
WHISPER_LANG = os.getenv("YTRAG_WHISPER_LANG", "en")  # TEST THIS FIRST: `ytrag langtest`

# --- chunking ----------------------------------------------------------------
CHUNK_SECONDS = int(os.getenv("YTRAG_CHUNK_SECONDS", 75))
CHUNK_OVERLAP_SECONDS = int(os.getenv("YTRAG_CHUNK_OVERLAP", 15))
MIN_CHUNK_WORDS = int(os.getenv("YTRAG_MIN_CHUNK_WORDS", 15))
SEEK_LEAD_SECONDS = int(os.getenv("YTRAG_SEEK_LEAD", 5))  # land slightly early

# --- embeddings --------------------------------------------------------------
EMBED_BACKEND = os.getenv("YTRAG_EMBED", "local")  # local | gemini
EMBED_MODEL = os.getenv("YTRAG_EMBED_MODEL", "BAAI/bge-m3")
QUERY_PREFIX = os.getenv("YTRAG_QUERY_PREFIX", "")  # bge-m3 needs none
# text-embedding-004 was retired Jan 2026; gemini-embedding-001 replaces it.
GEMINI_EMBED_MODEL = os.getenv("YTRAG_GEMINI_EMBED_MODEL", "gemini-embedding-001")
GEMINI_EMBED_DIM = int(os.getenv("YTRAG_GEMINI_EMBED_DIM", 768))

# --- LLM ---------------------------------------------------------------------
LLM_BACKEND = os.getenv("YTRAG_LLM", "gemini")  # gemini | anthropic | ollama
# gemini-2.0-flash was shut down June 2026. Check ai.google.dev for the current Flash id.
GEMINI_LLM_MODEL = os.getenv("YTRAG_GEMINI_LLM_MODEL", "gemini-3.8-flash")
ANTHROPIC_MODEL = os.getenv("YTRAG_ANTHROPIC_MODEL", "claude-sonnet-5-5")
OLLAMA_MODEL = os.getenv("YTRAG_OLLAMA_MODEL", "llama3.1")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

# --- retrieval ---------------------------------------------------------------
COLLECTION = os.getenv("YTRAG_COLLECTION", "dsa_lectures")
TOP_K = int(os.getenv("YTRAG_TOP_K", 6))
MAX_DISTANCE = float(os.getenv("YTRAG_MAX_DISTANCE", 0.75))  # cosine distance; tune with `ytrag eval`
INSTRUCTOR = os.getenv("YTRAG_INSTRUCTOR", "Pratyush")
