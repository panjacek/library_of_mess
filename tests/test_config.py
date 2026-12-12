from pathlib import Path

import pytest

from library_of_mess import config


def test_defaults_resolve_relative(isolated_env: Path) -> None:
    assert config.library_dir() == isolated_env / "library"
    assert config.db_path() == isolated_env / "library.parquet"
    assert config.thumbnails_dir() == isolated_env / "thumbs"


def test_embeddings_env_config(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMBEDDINGS_PATH", raising=False)
    monkeypatch.delenv("EMBEDDINGS_SERVER_URL", raising=False)

    assert config.embeddings_server_url() == "http://llama-cpp:3001/v1"
    monkeypatch.setenv("EMBEDDINGS_SERVER_URL", "http://elsewhere:9999/v1/")
    assert config.embeddings_server_url() == "http://elsewhere:9999/v1"

    # store name slugs per model so switching models never clobbers the other store
    monkeypatch.setenv("EMBEDDINGS_MODEL", "google/siglip2-base-patch16-224")
    assert config.embeddings_path().name == "embeddings_google-siglip2-base-patch16-224.npz"
    monkeypatch.setenv("EMBEDDINGS_MODEL", "embeddinggemma-2-Q8_0")
    assert config.embeddings_path().name == "embeddings_embeddinggemma-2-Q8_0.npz"


def test_search_min_margin_default_and_override(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert config.search_min_margin() == 0.03
    monkeypatch.setenv("SEARCH_MIN_MARGIN", "0.05")
    assert config.search_min_margin() == 0.05


def test_env_overrides(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIBRARY_DIR", "/data/media")
    monkeypatch.setenv("LIBRARY_DB", "/data/db.parquet")
    monkeypatch.setenv("THUMBNAILS_DIR", "/data/thumbs")

    assert str(config.library_dir()) == "/data/media"
    assert str(config.db_path()) == "/data/db.parquet"
    assert str(config.thumbnails_dir()) == "/data/thumbs"
