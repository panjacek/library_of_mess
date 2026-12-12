"""Runtime configuration: every path comes from the environment, read at call time.

Tests point these at tmp dirs, docker-compose points them at /library and
/data — the real database can never be reached by accident.
"""

import os
from pathlib import Path


def library_dir() -> Path:
    """Root of the media library (read-only usage)."""
    return Path(os.environ.get("LIBRARY_DIR", "./library"))


def db_path() -> Path:
    """Location of the parquet metadata database."""
    return Path(os.environ.get("LIBRARY_DB", "./library.parquet"))


def thumbnails_dir() -> Path:
    """Cache directory for generated thumbnails."""
    return Path(os.environ.get("THUMBNAILS_DIR", "./.cache/thumbnails"))


def embeddings_path() -> Path:
    """Location of the embedding store (npz), slugged per model so backends never mix."""
    if override := os.environ.get("EMBEDDINGS_PATH"):
        return Path(override)
    slug = os.environ.get("EMBEDDINGS_MODEL", "default").replace("/", "-").replace(":", "-")
    return Path(f"./.cache/embeddings_{slug}.npz")


def embeddings_server_url() -> str:
    """Base URL of the hosted llama-server OpenAI-compatible API."""
    return os.environ.get("EMBEDDINGS_SERVER_URL", "http://llama-cpp:3001/v1").rstrip("/")


def thumbnail_workers() -> int:
    """Parallel ffmpeg processes used for thumbnail batches."""
    return int(os.environ.get("THUMBNAIL_WORKERS", "4"))


def search_frame_interval() -> float:
    """Fallback seconds-between-frames when a video's duration is unknown."""
    return float(os.environ.get("SEARCH_FRAME_INTERVAL", "10"))


def search_frames_per_video() -> int:
    """Target sampled frames per video, spaced evenly across its duration."""
    return int(os.environ.get("SEARCH_FRAMES_PER_VIDEO", "12"))


def search_index_budget() -> int:
    """Max videos sampled per search-page visit (0 disables new sampling)."""
    return int(os.environ.get("SEARCH_INDEX_BUDGET", "25"))


def search_min_margin() -> float:
    """Warn when top cosine minus corpus median falls below this (soft reject heuristic)."""
    return float(os.environ.get("SEARCH_MIN_MARGIN", "0.03"))
