"""Não depende de dados nem de rede: todo .py compila e todo notebook é JSON válido com
células de código sintaticamente corretas (magics ignoradas)."""
import ast, json, py_compile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("rel", ["api", "dashboard", "scripts"])
def test_python_sources_compile(rel):
    files = list((ROOT / rel).rglob("*.py"))
    assert files, f"nenhum .py em {rel}/"
    for f in files:
        py_compile.compile(str(f), doraise=True, cfile=str(Path("/tmp") / (f.name + "c")))


def test_notebooks_are_valid_json_and_code_parses():
    nbs = sorted((ROOT / "notebooks").glob("*.ipynb"))
    if not nbs:
        pytest.skip("sem notebooks/.")
    for nb in nbs:
        d = json.loads(nb.read_text(encoding="utf-8"))
        for i, c in enumerate(d["cells"]):
            if c["cell_type"] != "code":
                continue
            src = "".join(c["source"])
            src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))
            try:
                ast.parse(src)
            except SyntaxError as e:
                pytest.fail(f"{nb.name} célula {i}: {e}")
