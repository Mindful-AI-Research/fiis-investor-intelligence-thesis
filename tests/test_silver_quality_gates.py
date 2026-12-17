"""
tests/test_silver_quality_gates.py — Quality Gates do Silver (NB02)
Investor Intelligence Platform — FIIs Brasil

Valida os 3 quality gates documentados (IDs não nulos, word_count>=30,
dedup por article_id) direto contra silver_articles.parquet.
Roda após: NB02_bronze_to_silver.ipynb
"""
import json

import pandas as pd
import pytest

from conftest import skip_if_missing

MIN_WORD_COUNT = 30


@pytest.fixture(scope="module")
def df_silver(silver_dir):
    path = silver_dir / "silver_articles.parquet"
    skip_if_missing(path, "NB02_bronze_to_silver.ipynb")
    return pd.read_parquet(path)


def test_gate1_no_null_ids_or_urls(df_silver):
    assert df_silver["article_id"].notna().all()
    assert df_silver["url"].notna().all()


def test_gate2_min_word_count(df_silver):
    below_threshold = df_silver[df_silver["word_count"] < MIN_WORD_COUNT]
    assert below_threshold.empty, (
        f"{len(below_threshold)} artigos com word_count < {MIN_WORD_COUNT} "
        "passaram pelo Gate 2 — verifique o filtro no NB02."
    )


def test_gate3_dedup_by_article_id(df_silver):
    dupes = df_silver["article_id"].duplicated().sum()
    assert dupes == 0, f"{dupes} article_id duplicados sobreviveram ao Gate 3."


def test_silver_has_20_base_columns_or_more(df_silver):
    """O Silver base (pré-NB05) documenta 20 colunas. Não falha se houver
    mais (ex: já enriquecido), só se faltar."""
    assert len(df_silver.columns) >= 20, (
        f"Silver tem só {len(df_silver.columns)} colunas — esperado >= 20."
    )


def test_source_label_populated(df_silver):
    if "source_label" not in df_silver.columns:
        pytest.skip("source_label não presente nesta versão do Silver.")
    assert df_silver["source_label"].notna().all()


def test_published_dt_is_iso8601_when_present(df_silver):
    if "published_dt" not in df_silver.columns:
        pytest.skip("published_dt não presente nesta versão do Silver.")
    sample = df_silver["published_dt"].dropna().head(50)
    for val in sample:
        assert "T" in val and val.endswith("Z"), f"Data fora do padrão ISO 8601 UTC: {val}"


def test_silver_volume_within_expected_range(df_silver):
    """Métrica esperada: 200–3.000 artigos pós quality gates (ver README)."""
    n = len(df_silver)
    assert n > 0, "Silver vazio — todos os artigos foram descartados pelos gates."
    if not (200 <= n <= 3000):
        pytest.skip(
            f"Silver tem {n:,} registros, fora da faixa esperada (200–3.000) "
            "— não é uma falha, mas vale investigar antes do deploy."
        )


def test_processing_report_gate_counts_are_monotonic(silver_dir):
    """Cada gate só pode reduzir ou manter a contagem, nunca aumentar."""
    report_path = silver_dir / "silver_processing_report.json"
    if not report_path.exists():
        pytest.skip("silver_processing_report.json não encontrado.")
    report = json.loads(report_path.read_text())
    counts = [
        report.get("bronze_records_loaded", 0),
        report.get("gate_1_null_ids", 0),
        report.get("gate_2_word_count", 0),
        report.get("gate_3_dedup", 0),
    ]
    assert counts == sorted(counts, reverse=True), (
        f"Contagens dos gates não são monotonicamente decrescentes: {counts}"
    )
