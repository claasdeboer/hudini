import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """Fixed-seed RNG for data generators. Fresh instance per test for isolation."""
    return np.random.default_rng(42)


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    """Keep every test out of the real user cache: ``hudini serve``
    and ``hudini index`` put their index file there by default."""
    monkeypatch.setenv("HUDINI_CACHE_DIR", str(tmp_path / "hudini-cache"))
