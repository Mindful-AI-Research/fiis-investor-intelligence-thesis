"""Regra do projeto: toda documentação existe em português (docs/pt-br) e em inglês (docs/en).
Falha se: um doc pt-br não está no DOCS_MAP.json; há doc em inglês fora do mapa; um par existente não
tem os links de troca de idioma. Traduções ainda pendentes geram AVISO (não falham) até o fim da migração."""
import json
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
MAP_FILE = DOCS / "DOCS_MAP.json"


@pytest.fixture(scope="module")
def doc_map():
    if not MAP_FILE.exists():
        pytest.skip("docs/DOCS_MAP.json não existe neste checkout.")
    return json.loads(MAP_FILE.read_text(encoding="utf-8"))


def test_every_portuguese_doc_is_in_the_map(doc_map):
    pt_docs = {str(p.relative_to(DOCS / "pt-br")).replace("\\", "/") for p in (DOCS / "pt-br").rglob("*.md")}
    missing = sorted(pt_docs - set(doc_map))
    assert not missing, f"Docs em pt-br fora do DOCS_MAP.json (adicione o par em inglês): {missing}"


def test_no_orphan_english_docs(doc_map):
    en_docs = {str(p.relative_to(DOCS / "en")).replace("\\", "/") for p in (DOCS / "en").rglob("*.md")}
    orphans = sorted(en_docs - set(doc_map.values()))
    assert not orphans, f"Docs em inglês sem par em português no DOCS_MAP.json: {orphans}"


def test_existing_pairs_have_language_links(doc_map):
    bad = []
    for pt, en in doc_map.items():
        p, e = DOCS / "pt-br" / pt, DOCS / "en" / en
        if p.exists() and e.exists():
            tp, te = p.read_text(encoding="utf-8"), e.read_text(encoding="utf-8")
            if "🇬🇧 English" not in tp[:300] or "🇧🇷 Português" not in te[:300]:
                bad.append(pt)
    assert not bad, f"Pares sem link de troca de idioma no topo: {bad}"


def test_translation_status_warning(doc_map):
    pending = sorted(pt for pt, en in doc_map.items() if not (DOCS / "en" / en).exists())
    if pending:
        warnings.warn(f"{len(pending)} doc(s) ainda sem versão em inglês: {pending}")
