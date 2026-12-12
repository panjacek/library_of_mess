"""Pluggable encoder backend for the semantic-search stack.

One backend today: a hosted llama-server running EmbeddingGemma-2 (ADR 0003).
The HTTP client is stdlib-only — importing this package never pulls an ML
stack, and a dead server surfaces as an actionable EmbeddingBackendError
at encode time instead of a crash at import time.
"""

from library_of_mess.embeddings import EmbeddingBackendError, ImageEncoder, TextEncoder
from library_of_mess.encoders.llama_server import (
    LlamaServerBackend,
    configured_model_id,
    server_ready,
)

__all__ = [
    "EmbeddingBackendError",
    "ImageEncoder",
    "LlamaServerBackend",
    "TextEncoder",
    "build_encoders",
    "configured_model_id",
    "server_ready",
]


def build_encoders() -> tuple[ImageEncoder, TextEncoder]:
    """Return (image, text) encoder callables backed by the hosted llama-server."""
    backend = LlamaServerBackend()
    return backend.encode_images, backend.encode_texts
