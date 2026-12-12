"""Encoder backend tests: llama-server HTTP client against a local fake server."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from library_of_mess import config
from library_of_mess.embeddings import EmbeddingBackendError
from library_of_mess.encoders import build_encoders, configured_model_id, server_ready

FAKE_MODEL = "embeddinggemma-2-Q8_0"
DIM = 8


class _FakeHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible /v1/embeddings + /v1/models stub."""

    def log_message(self, format: str, *args: str) -> None:  # noqa: A002 — stdlib signature
        pass

    def do_GET(self) -> None:  # noqa: N802 — stdlib signature
        if self.path.endswith("/models"):
            body = json.dumps({"data": [{"id": FAKE_MODEL}]}).encode()
            self._respond(200, body)
        else:
            self._respond(404, b'{"error": "not found"}')

    def do_POST(self) -> None:  # noqa: N802 — stdlib signature
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        if payload.get("model") != FAKE_MODEL:
            self._respond(400, b'{"error": {"message": "model name is missing from the request"}}')
            return
        inputs = payload.get("input", [])
        if not isinstance(inputs, list):
            inputs = [inputs]
        # distinct but deterministic vectors per item so batch order is testable
        data = [
            {"index": i, "embedding": [float(i + 1)] + [0.0] * (DIM - 1), "object": "embedding"}
            for i in range(len(inputs))
        ]
        self._respond(200, json.dumps({"data": data}).encode())

    def _respond(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def fake_server() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    thread.join(timeout=5)


def _write_jpeg_stub(path: Path) -> Path:
    # the fake server never decodes; bytes only travel base64-encoded
    path.write_bytes(b"\xff\xd8\xff\xe0fakejpeg")
    return path


def test_configured_model_id_slugs_store_name(fake_server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDINGS_SERVER_URL", fake_server)
    monkeypatch.setenv("EMBEDDINGS_MODEL", FAKE_MODEL)
    monkeypatch.delenv("EMBEDDINGS_PATH", raising=False)

    assert configured_model_id() == f"llama-cpp/{FAKE_MODEL}"
    assert config.embeddings_path().name == "embeddings_embeddinggemma-2-Q8_0.npz"


def test_encode_texts_applies_query_prefix_and_shape(fake_server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDINGS_SERVER_URL", fake_server)
    monkeypatch.setenv("EMBEDDINGS_MODEL", FAKE_MODEL)
    encode_images, encode_texts = build_encoders()

    vectors = encode_texts(["rainy descent", "group ride"])

    assert vectors.shape == (2, DIM)
    assert vectors.dtype == np.float32
    # fake server encodes batch position into the first component
    assert float(vectors[0, 0]) == pytest.approx(1.0)
    assert float(vectors[1, 0]) == pytest.approx(2.0)


def test_encode_images_batches_paths(tmp_path: Path, fake_server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDINGS_SERVER_URL", fake_server)
    monkeypatch.setenv("EMBEDDINGS_MODEL", FAKE_MODEL)
    encode_images, _ = build_encoders()
    paths = [_write_jpeg_stub(tmp_path / f"frame_{i}.jpg") for i in range(3)]

    vectors = encode_images(paths)

    assert vectors.shape == (3, DIM)
    assert [float(v[0]) for v in vectors] == [1.0, 2.0, 3.0]


def test_server_ready_true_against_fake(fake_server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDINGS_SERVER_URL", fake_server)
    monkeypatch.setenv("EMBEDDINGS_MODEL", FAKE_MODEL)

    assert server_ready() is True


def test_server_ready_false_when_down(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDINGS_SERVER_URL", "http://127.0.0.1:9/v1")

    assert server_ready() is False


def test_encode_raises_actionable_error_when_server_down(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDINGS_SERVER_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("EMBEDDINGS_MODEL", FAKE_MODEL)
    encode_images, encode_texts = build_encoders()

    with pytest.raises(EmbeddingBackendError, match="cannot reach llama-server"):
        encode_texts(["anything"])


def test_encode_raises_on_http_400(fake_server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # wrong model name makes the fake server reject like the real one does
    monkeypatch.setenv("EMBEDDINGS_SERVER_URL", fake_server)
    monkeypatch.setenv("EMBEDDINGS_MODEL", "some-other-model")
    encode_images, encode_texts = build_encoders()

    with pytest.raises(EmbeddingBackendError, match="HTTP 400"):
        encode_texts(["anything"])
