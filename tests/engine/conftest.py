import pytest


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("BOYAU_DEVICE", "cpu")
