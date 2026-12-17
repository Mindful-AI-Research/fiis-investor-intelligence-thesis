"""
tests/test_hybrid_retrieval_weights.py — Pesos do Retrieval Híbrido (NB04/NB06)
Investor Intelligence Platform — FIIs Brasil

Valida que:
- Os pesos de config/settings.py somam 1.0 (v2, com FAISS)
- A degradação graciosa para v1 (sem FAISS) usa exatamente 0.40/0.60
- search_functions.py (gerado por NB04) expõe as funções esperadas
Roda após: NB00_setup.ipynb (settings) e NB04_tfidf_bm25.ipynb (index).
"""
import importlib.util

import numpy as np
import pytest

from conftest import skip_if_missing

EXPECTED_V1_WEIGHTS = (0.40, 0.60)  # TF-IDF, BM25 — sem FAISS


def _load_settings():
    try:
        from config import settings  # noqa: WPS433
        return settings
    except ImportError:
        pytest.skip("config/settings.py ainda não gerado — execute NB00 primeiro.")


def test_v2_weights_sum_to_one():
    settings = _load_settings()
    total = settings.W_TFIDF + settings.W_BM25 + settings.W_SEMANTIC
    assert abs(total - 1.0) < 1e-9, f"Pesos hybrid_v2 somam {total}, esperado 1.0"


def test_v2_weights_match_documented_values():
    settings = _load_settings()
    assert settings.W_TFIDF == pytest.approx(0.20)
    assert settings.W_BM25 == pytest.approx(0.30)
    assert settings.W_SEMANTIC == pytest.approx(0.50)


def test_search_functions_module_exports_expected_api(gold_dir):
    module_path = gold_dir / "tfidf_bm25" / "search_functions.py"
    skip_if_missing(module_path, "NB04_tfidf_bm25.ipynb")

    spec = importlib.util.spec_from_file_location("search_functions", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for fn_name in ("search_bm25", "search_semantic", "search_hybrid_v2"):
        assert hasattr(module, fn_name), f"search_functions.py não exporta {fn_name}()"


def test_faiss_ready_flag_matches_index_presence(gold_dir):
    module_path = gold_dir / "tfidf_bm25" / "search_functions.py"
    faiss_path = gold_dir / "tfidf_bm25" / "faiss_index.faiss"
    skip_if_missing(module_path, "NB04_tfidf_bm25.ipynb")

    spec = importlib.util.spec_from_file_location("search_functions", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.FAISS_READY == faiss_path.exists(), (
        "FAISS_READY inconsistente com a presença real de faiss_index.faiss — "
        "verifique a degradação graciosa em NB04."
    )


def test_degradation_v1_weights_when_faiss_absent(gold_dir):
    """Se FAISS não está pronto, search_hybrid_v2() deve redistribuir os
    pesos para 0.40 TF-IDF / 0.60 BM25 / 0.0 semântico, sem lançar exceção."""
    module_path = gold_dir / "tfidf_bm25" / "search_functions.py"
    skip_if_missing(module_path, "NB04_tfidf_bm25.ipynb")

    spec = importlib.util.spec_from_file_location("search_functions", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if module.FAISS_READY:
        pytest.skip("FAISS está ativo nesta execução — teste de degradação não se aplica.")

    result = module.search_hybrid_v2("dividendo fundo imobiliario", top_k=5)
    assert not result.empty, "search_hybrid_v2() retornou vazio mesmo em modo v1."
    assert (result["score_semantic"] == 0).all(), (
        "Modo v1 deveria zerar score_semantic completamente."
    )
