import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RAG = ROOT / "data" / "packs" / "rag"
RAG_DEV = RAG / "dev"
RAG_GOLD = RAG / "dev_gold"


def need(path: Path):
    if not path.exists():
        pytest.skip(f"нет данных: {path.relative_to(ROOT)}")
    return path


@pytest.fixture(scope="session")
def rag_dev() -> Path:
    return need(RAG_DEV)


@pytest.fixture(scope="session")
def rag_gold() -> Path:
    return need(RAG_GOLD)
