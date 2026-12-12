"""Embeddings via a hosted llama-server (OpenAI-compatible /v1/embeddings).

The server is managed outside this repo — docker, systemd, another box.
The app only needs EMBEDDINGS_SERVER_URL reachable. EmbeddingGemma-2 maps
text and images into one shared 768d space; text queries carry the task
prefix the model was trained with. No ML deps in this module: stdlib HTTP
plus the numpy every install already has.
"""

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from library_of_mess.config import embeddings_server_url
from library_of_mess.embeddings import EmbeddingBackendError

DEFAULT_MODEL = "embeddinggemma-2-Q8_0"
QUERY_PREFIX = "task: search result | query: "
# image requests are heavy; keep batches modest so one slow frame cannot stall a huge chunk
MAX_BATCH = 32


def _server_model_name() -> str:
    """Model name as the llama-server knows it (request `model` field)."""
    return os.environ.get("EMBEDDINGS_MODEL", DEFAULT_MODEL)


def configured_model_id() -> str:
    """Identity stamped into the embedding store — must change when the server model changes."""
    return f"llama-cpp/{_server_model_name()}"


def server_ready() -> bool:
    """True when the server answers /v1/models and lists the configured model."""
    try:
        with urllib.request.urlopen(f"{embeddings_server_url()}/models", timeout=5) as resp:  # noqa: S310 # nosec B310
            listed = [entry.get("id", "") for entry in json.loads(resp.read()).get("data", [])]
    except urllib.error.URLError, TimeoutError, OSError, ValueError, AttributeError:
        return False
    return _server_model_name() in listed


class LlamaServerBackend:
    """Image+text encoders backed by a remote llama-server embedding model."""

    def encode_images(self, thumb_paths: list[Path]) -> np.ndarray:
        """Encode a batch of image files to (n, dim) float32 embeddings."""
        items = [
            {
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(p.read_bytes()).decode()}"},
                    }
                ]
            }
            for p in thumb_paths
        ]
        return self._embed(items)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of queries to (n, dim) float32 embeddings."""
        return self._embed([QUERY_PREFIX + text for text in texts])

    def _embed(self, items: list[Any]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for start in range(0, len(items), MAX_BATCH):
            rows.extend(np.asarray(vec, dtype=np.float32) for vec in self._post(items[start : start + MAX_BATCH]))
        if not rows:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack(rows)

    def _post(self, items: list[Any]) -> list[list[float]]:
        body = json.dumps({"model": _server_model_name(), "input": items}).encode()
        request = urllib.request.Request(  # noqa: S310 — URL comes from config env, not user input
            f"{embeddings_server_url()}/embeddings",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as resp:  # noqa: S310 # nosec B310
                data = json.loads(resp.read()).get("data", [])
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise EmbeddingBackendError(
                f"llama-server rejected the embedding request (HTTP {exc.code}): {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise EmbeddingBackendError(
                f"cannot reach llama-server at {embeddings_server_url()} "
                f"({exc}) — start it or set EMBEDDINGS_SERVER_URL"
            ) from exc
        if not data:
            raise EmbeddingBackendError(f"llama-server returned no embeddings at {embeddings_server_url()}")
        data = sorted(data, key=lambda entry: entry.get("index", 0))
        return [entry["embedding"] for entry in data]
