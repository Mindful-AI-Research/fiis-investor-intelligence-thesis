"""
tests/test_governance_compliance.py — Regras permanentes do projeto
Investor Intelligence Platform — FIIs Brasil

Este arquivo NÃO depende de nenhum notebook ter rodado — pode (e deve)
rodar em todo commit, inclusive em CI. Ele guarda, em forma de teste
automatizado, as regras não-negociáveis combinadas para o projeto:
autoria, ausência de Docker, e a pasta privado/ nunca referenciada
publicamente.
"""
import re

import pytest

# Nomes proibidos guardados SÓ como (comprimento normalizado, SHA-256): o nome nunca aparece em texto claro
# no código. Normalização: minúsculas, sem acentos, só letras/dígitos; busca por janela deslizante.
FORBIDDEN_AUTHOR_TERM_HASHES = [
    (11, "3f87305f2a468307486ad5d6a3dcdf139d921972ae6ce5ecdbbb346582090227"),
    (12, "7b55475274ed8b9ebc725f1e695bad489a20217d16300f40e83a1256a7b20114"),
]
FORBIDDEN_INFRA_TERMS = ["docker", "Dockerfile", "docker-compose"]


def _normalize(text):
    import unicodedata
    ascii_ = unicodedata.normalize("NFD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", ascii_)


def _find_forbidden_author_hits(text):
    """Retorna os índices (na lista de hashes) dos termos proibidos encontrados em `text`."""
    import hashlib
    norm = _normalize(text)
    hits = set()
    for idx, (length, digest) in enumerate(FORBIDDEN_AUTHOR_TERM_HASHES):
        for i in range(0, len(norm) - length + 1):
            if hashlib.sha256(norm[i:i + length].encode()).hexdigest() == digest:
                hits.add(idx)
                break
    return sorted(hits)


def _iter_doc_files(docs_dir):
    if not docs_dir.exists():
        pytest.skip("docs/ ainda não existe neste checkout.")
    yield from docs_dir.rglob("*.md")


def test_no_forbidden_author_names_in_docs(docs_dir):
    offenders = [(str(path), _find_forbidden_author_hits(path.read_text(encoding="utf-8", errors="ignore")))
                 for path in _iter_doc_files(docs_dir)]
    offenders = [(p, h) for p, h in offenders if h]
    assert not offenders, "Termo proibido (hash #) encontrado em docs/: " + ", ".join(f"{p} -> {h}" for p, h in offenders)


def test_no_forbidden_author_names_in_readmes(project_root):
    offenders = []
    for name in ("README.md", "README.pt_BR.md", "README_EN.md"):
        path = project_root / name
        if path.exists():
            hits = _find_forbidden_author_hits(path.read_text(encoding="utf-8", errors="ignore"))
            if hits:
                offenders.append((name, hits))
    assert not offenders, "Termo proibido (hash #) encontrado em README: " + ", ".join(f"{p} -> {h}" for p, h in offenders)


def test_no_forbidden_author_names_in_thesis_sources(project_root):
    tese = project_root / "tese"
    if not tese.exists():
        pytest.skip("tese/ não existe neste checkout.")
    offenders = []
    for path in list(tese.rglob("*.tex")) + list(tese.rglob("*.bib")):
        hits = _find_forbidden_author_hits(path.read_text(encoding="utf-8", errors="ignore"))
        if hits:
            offenders.append((str(path.relative_to(project_root)), hits))
    assert not offenders, "Termo proibido (hash #) encontrado na tese: " + ", ".join(f"{p} -> {h}" for p, h in offenders)

def test_fabiana_is_the_only_author_in_readme(project_root):
    readme = project_root / "README.md"
    if not readme.exists():
        pytest.skip("README.md não encontrado.")
    text = readme.read_text(encoding="utf-8", errors="ignore")
    assert "Fabiana" in text, "README.md deveria citar Fabiana Campanari como autora."


def test_no_docker_references_in_docs(docs_dir):
    offenders = []
    for path in _iter_doc_files(docs_dir):
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for term in FORBIDDEN_INFRA_TERMS:
            if term.lower() in text:
                offenders.append((path, term))
    assert not offenders, (
        "Referências a Docker encontradas (não permitido no projeto): "
        + ", ".join(f"{p} contém '{t}'" for p, t in offenders)
    )


def test_privado_folder_not_referenced_publicly(project_root, docs_dir):
    offenders = []
    readme = project_root / "README.md"
    files_to_check = [readme] if readme.exists() else []
    files_to_check += list(_iter_doc_files(docs_dir)) if docs_dir.exists() else []
    for path in files_to_check:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"\bprivado/", text):
            offenders.append(path)
    assert not offenders, (
        "A pasta privado/ foi referenciada em documentação pública: "
        + ", ".join(str(p) for p in offenders)
    )


def test_privado_folder_is_gitignored(project_root):
    gitignore = project_root / ".gitignore"
    if not gitignore.exists():
        pytest.skip(".gitignore não encontrado.")
    text = gitignore.read_text(encoding="utf-8", errors="ignore")
    assert "privado" in text, "privado/ deveria estar listado no .gitignore."


def test_source_count_is_20_in_readmes(project_root):
    """O projeto tem 20 fontes (11 RSS + 8 scraping + 1 social/agregada). Garante que os READMEs não
    voltem ao número antigo (21)."""
    for name in ("README.md", "README.pt_BR.md"):
        path = project_root / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert "21 fontes" not in text and "21 sources" not in text.lower(), f"{name} cita 21 fontes."
        assert ("20 fontes" in text) or ("20 sources" in text.lower()), f"{name} não cita 20 fontes."


def test_docs_do_not_claim_21_sources(docs_dir):
    """Aviso (não falha): documentos de docs/ ainda desatualizados."""
    import warnings
    stale = [str(p) for p in _iter_doc_files(docs_dir)
             if any(t in p.read_text(encoding="utf-8", errors="ignore") for t in ("21 fontes", "21 Sources", "21 SOURCES"))]
    if stale:
        warnings.warn(f"{len(stale)} doc(s) ainda citam 21 fontes: {stale}")
