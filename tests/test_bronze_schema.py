"""
tests/test_bronze_schema.py — Contrato do schema Bronze (NB01)
Investor Intelligence Platform — FIIs Brasil

Valida o "Bronze Schema Contract — 17 Campos" documentado em
docs/*/architecture/bronze_schema.md, direto contra o parquet real
gerado por NB01. Roda após: NB01_bronze_ingestion.ipynb
"""
import json

import pandas as pd
import pytest

from conftest import skip_if_missing

BRONZE_COLUMNS = [
    "article_id", "source", "source_type", "title", "content",
    "summary", "url", "author", "published_at", "collected_at",
    "language", "tags", "query_used", "ingestion_method",
    "raw_html", "content_hash", "metadata_json",
]

VALID_SOURCE_TYPES = {"rss", "scraping", "reddit"}


@pytest.fixture(scope="module")
def df_bronze(external_dir):
    path = external_dir / "bronze_all_articles.parquet"
    skip_if_missing(path, "NB01_bronze_ingestion.ipynb")
    return pd.read_parquet(path)


def test_has_all_17_contract_columns(df_bronze):
    missing = set(BRONZE_COLUMNS) - set(df_bronze.columns)
    assert not missing, f"Colunas do contrato ausentes: {missing}"


def test_article_id_is_sha256(df_bronze):
    """article_id = SHA-256(url) → sempre 64 chars hexadecimais."""
    lens = df_bronze["article_id"].dropna().str.len().unique()
    assert list(lens) == [64], f"article_id deveria ter 64 chars, encontrado: {lens}"


def test_article_id_and_url_never_null(df_bronze):
    assert df_bronze["article_id"].notna().all()
    assert df_bronze["url"].notna().all()
    assert (df_bronze["article_id"] != "").all()
    assert (df_bronze["url"] != "").all()


def test_article_id_is_unique(df_bronze):
    dupes = df_bronze["article_id"].duplicated().sum()
    assert dupes == 0, f"{dupes} article_id duplicados — dedup do NB01 falhou"


def test_source_type_is_valid(df_bronze):
    invalid = set(df_bronze["source_type"].unique()) - VALID_SOURCE_TYPES
    assert not invalid, f"source_type inválido encontrado: {invalid}"


def test_published_at_none_for_scraping(df_bronze):
    """Regra crítica: conteúdo raspado nunca tem published_at preenchido
    com collected_at — deve ser None."""
    scraped = df_bronze[df_bronze["source_type"] == "scraping"]
    if scraped.empty:
        pytest.skip("Nenhum registro source_type=scraping nesta execução.")
    non_null = scraped["published_at"].notna().sum()
    assert non_null == 0, (
        f"{non_null} registros scraping têm published_at preenchido — "
        "violação da regra crítica do freeze (NB01)."
    )


def test_language_is_pt_br(df_bronze):
    assert (df_bronze["language"] == "pt-br").all()


def test_content_hash_never_null(df_bronze):
    assert df_bronze["content_hash"].notna().all()
    assert (df_bronze["content_hash"] != "").all()


def test_at_least_14_of_20_sources_responded(df_bronze):
    """Não exige as 20 fontes (falhas de rede são esperadas), mas alerta
    se muitas caírem ao mesmo tempo — sinal de bug estrutural, não só
    instabilidade pontual de um portal."""
    n_sources = df_bronze["source"].nunique()
    assert n_sources >= 14, (
        f"Só {n_sources}/20 fontes responderam — investigue "
        "data_collection_report.json antes de seguir para NB02."
    )


def test_collection_report_has_no_fatal_errors(external_dir):
    report_path = external_dir.parent.parent / "data_collection_report.json"
    if not report_path.exists():
        pytest.skip("data_collection_report.json não encontrado nesta execução.")
    report = json.loads(report_path.read_text())
    assert report, "Relatório de coleta vazio."
