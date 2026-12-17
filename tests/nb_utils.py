"""Helpers para testar lógica que vive nos notebooks (sem executá-los inteiros).

load_nb_namespace(): executa só definições "puras" (funções sem decorador, imports seguros,
constantes literais e re.compile) das células de código — nunca chamadas de Spark, leitura de
disco ou rede. nb_literal(): extrai um dicionário/lista literal por padrão regex (como o
script gerar_apendices.py faz para a tese), inclusive dentro de funções decoradas (UDF)."""
import ast, json, re, unicodedata
from pathlib import Path

import numpy as np
import pytest

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"
SAFE_MODULES = {"re", "unicodedata", "numpy", "typing", "collections", "math", "json", "random"}


def _cells(nb_name):
    path = NB_DIR / nb_name
    if not path.exists():
        pytest.skip(f"{nb_name} não encontrado em notebooks/.")
    d = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in d["cells"] if c["cell_type"] == "code"]


def nb_source(nb_name):
    return "\n".join(_cells(nb_name))


def load_nb_namespace(nb_name, extra=None):
    ns = {"re": re, "unicodedata": unicodedata, "np": np}
    ns.update(extra or {})
    for src in _cells(nb_name):
        try:
            tree = ast.parse(src)
        except SyntaxError:        # células com magics (%pip etc.)
            continue
        for node in tree.body:
            ok = False
            if isinstance(node, ast.FunctionDef) and not node.decorator_list:
                ok = True
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = (node.module if isinstance(node, ast.ImportFrom) else node.names[0].name).split(".")[0]
                ok = mod in SAFE_MODULES
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                try:
                    ast.literal_eval(node.value); ok = True
                except Exception:
                    ok = (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                          and getattr(node.value.func.value, "id", "") == "re" and node.value.func.attr == "compile")
            if ok:
                try:
                    exec(compile(ast.Module([node], []), nb_name, "exec"), ns)
                except Exception:
                    pass
    return ns


def nb_literal(nb_name, pattern):
    src = nb_source(nb_name)
    m = re.search(pattern, src)
    if not m:
        pytest.skip(f"padrão não encontrado em {nb_name}: {pattern}")
    i = m.end() - 1
    abre = src[i]; fecha = {"{": "}", "[": "]"}[abre]; prof = 0
    for j in range(i, len(src)):
        prof += (src[j] == abre) - (src[j] == fecha)
        if prof == 0:
            return ast.literal_eval(src[i:j + 1])
    raise ValueError("literal não fechado")
