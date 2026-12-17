"""
tests/conftest.py — Fixtures compartilhadas
Investor Intelligence Platform — FIIs Brasil

Todas as fixtures de path retornam o caminho, mas os testes que
dependem de arquivos gerados pelo pipeline usam pytest.skip() quando
o artefato ainda não existe — isso permite rodar a suíte incrementalmente
conforme cada notebook (NB01→NB07) é executado, sem falhas falsas por
"ainda não chegamos lá".
"""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def external_dir(project_root) -> Path:
    return project_root / "data" / "external"


@pytest.fixture(scope="session")
def silver_dir(project_root) -> Path:
    return project_root / "data" / "silver"


@pytest.fixture(scope="session")
def gold_dir(project_root) -> Path:
    return project_root / "data" / "gold"


@pytest.fixture(scope="session")
def docs_dir(project_root) -> Path:
    return project_root / "docs"


def skip_if_missing(path: Path, notebook: str) -> None:
    """Skip (não falha) se o artefato do pipeline ainda não foi gerado."""
    if not path.exists():
        pytest.skip(f"{path.name} ainda não gerado — execute {notebook} primeiro.")
