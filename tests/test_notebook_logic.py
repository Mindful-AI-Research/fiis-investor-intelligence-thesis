"""Lógica dos notebooks (NB03, NB05, NB06, NB09). Cada teste cobre um defeito REAL encontrado
na auditoria (ver tese, Tabela de falhas) para que ele não volte."""
import unicodedata

import pandas as pd
import pytest

from conftest import skip_if_missing
from nb_utils import load_nb_namespace, nb_literal


# ---------------- NB03: contexto negativo ----------------
@pytest.fixture(scope="module")
def nb03():
    ns = load_nb_namespace("NB03_word_count_mapreduce.ipynb", extra={"STOPWORDS_PT": set()})
    if "negative_ctx_ratio" not in ns:
        pytest.skip("negative_ctx_ratio não pôde ser carregada do NB03.")
    return ns


def test_term_is_not_its_own_negative_context(nb03):
    """Regressão: a janela incluía o próprio termo, e como 'risco' pertence a NEGATIVE_WORDS a
    razão era 1,0 por tautologia."""
    assert nb03["negative_ctx_ratio"]("o risco aumentou muito no setor", "risco") == 0.0


def test_neighbor_negative_word_counts(nb03):
    assert nb03["negative_ctx_ratio"]("o risco e a queda preocupam bastante", "risco") == 1.0


def test_tokenizer_normalizes_accents_before_matching(nb03):
    """A função normaliza acentos (o texto 'vacância' casa com o termo 'vacancia'). Atenção: o defeito
    histórico estava no LAÇO da célula (filtro 'term in texto_cru'), coberto pelo teste de dados abaixo."""
    r = nb03["negative_ctx_ratio"]("A vacância subiu e a inadimplência também", "vacancia")
    assert r == 1.0


# ---------------- NB05: léxico ----------------
def test_lexicon_keys_are_normalized_ascii():
    """Regressão: 'sólido' (com acento) nunca casa com tokens normalizados."""
    lex = nb_literal("NB05_contextual_sentiment.ipynb", r"FII_LEXICON[^=\n]*=\s*\{")
    bad = [k for k in lex if k != unicodedata.normalize("NFD", k).encode("ascii", "ignore").decode()]
    assert not bad, f"Chaves do léxico com acento (nunca casam): {bad}"


def test_documented_lexicon_equals_production_udf():
    """Regressão: a UDF de produção tinha ~40 termos; a tese documenta 76."""
    doc = nb_literal("NB05_contextual_sentiment.ipynb", r"FII_LEXICON[^=\n]*=\s*\{")
    udf = nb_literal("NB05_contextual_sentiment.ipynb", r"\n\s+LEX\s*=\s*\{")
    nz = {k: v for k, v in doc.items() if v != 0}
    assert set(nz) == set(udf), f"divergência: {sorted(set(nz) ^ set(udf))}"
    assert all(nz[k] == udf[k] for k in udf)
    assert len(udf) == 76
    assert sum(v > 0 for v in udf.values()) == 38 and sum(v < 0 for v in udf.values()) == 38


@pytest.fixture(scope="module")
def nb05():
    lex = nb_literal("NB05_contextual_sentiment.ipynb", r"FII_LEXICON[^=\n]*=\s*\{")
    ns = load_nb_namespace("NB05_contextual_sentiment.ipynb", extra={"FII_LEXICON": lex, "TEXTBLOB_OK": False})
    if "sentiment_label" not in ns or "sentiment_score_lexicon" not in ns:
        pytest.skip("funções do NB05 não carregadas.")
    return ns


@pytest.mark.parametrize("texto,esperado", [
    ("O fundo pagou excelentes dividendos e proventos recordes este trimestre.", "positivo"),
    ("Crise, calote e prejuízo derrubam os fundos de papel.", "negativo"),
    ("Análise do portfólio de FIIs de tijolo no setor de galpões logísticos.", "neutro"),
])
def test_sentiment_smoke(nb05, texto, esperado):
    score, _, _ = nb05["sentiment_score_lexicon"](texto)
    assert nb05["sentiment_label"](score) == esperado


# ---------------- NB06: fórmula do MI Score (dados) ----------------
def test_mi_score_matches_documented_formula(gold_dir):
    p = gold_dir / "marketing_intelligence" / "mi_signals.parquet"
    skip_if_missing(p, "NB06_marketing_intelligence.ipynb")
    df = pd.read_parquet(p)
    esperado = (0.40 * df["relevance_avg"] + 0.30 * df["sentiment_avg"].abs()
                + 0.20 * df["opportunity_score"] + 0.10 * (df["mentions"] / 100).clip(upper=1.0))
    diff = (df["mi_score"] - esperado).abs().max()
    assert diff < 2e-3, f"mi_score diverge da fórmula documentada (max diff {diff:.4f})"


# ---------------- NB09: regra de corte n < 3 (dados) ----------------
def test_funds_below_min_articles_are_excluded_from_similarity(gold_dir):
    sim = gold_dir / "similarity"
    skip_if_missing(sim / "fii_top5_similares.parquet", "NB09_corpus_similarity.ipynb")
    cent = pd.read_parquet(sim / "fii_centroids.parquet")
    top = pd.read_parquet(sim / "fii_top5_similares.parquet")
    fracos = set(cent.loc[cent["n_artigos"] < 3, "ticker"])
    assert not (set(top["ticker_origem"]) | set(top["ticker_similar"])) & fracos, \
        "Fundo com menos de 3 artigos apareceu como origem ou vizinho."


def test_negative_context_has_docs_for_every_term_that_occurs(gold_dir):
    """Regressão do NB03: o filtro comparava o termo normalizado ao texto COM acentos; termos como
    'vacancia' e 'inadimplencia' apareciam no corpus (global_count > 0) mas saíam com n_docs = 0."""
    p = gold_dir / "word_count" / "negative_context.parquet"
    skip_if_missing(p, "NB03_word_count_mapreduce.ipynb")
    df = pd.read_parquet(p)
    ocorre = df[df["global_count"] > 0]
    zerados = ocorre[ocorre["n_docs_with_term"] == 0]["term"].tolist()
    assert not zerados, f"Termos que ocorrem no corpus mas têm 0 documentos: {zerados}"
