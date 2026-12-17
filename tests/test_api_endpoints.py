"""
tests/test_api_endpoints.py — Integração da API (api/app.py)
Investor Intelligence Platform — FIIs Brasil

Usa o TestClient do FastAPI direto sobre api.app:app — sem subir um
servidor real. Roda após NB07 (precisa dos parquet em data/gold/dashboard/).
Testes de /query são skippados se nenhuma API key de LLM estiver
configurada, já que nesse caso o comportamento correto é modo demo,
não uma resposta gerada — comportamento coberto separadamente.
"""
import os

import pytest

from conftest import skip_if_missing


@pytest.fixture(scope="module")
def client(gold_dir):
    dashboard_path = gold_dir / "dashboard" / "dashboard_articles.parquet"
    skip_if_missing(dashboard_path, "NB07_dashboard_dataset.ipynb")

    from fastapi.testclient import TestClient
    from api.app import app

    return TestClient(app)


def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "semantic_search_enabled" in body
    assert "data_available" in body


def test_articles_returns_list(client):
    resp = client.get("/articles", params={"limit": 5})
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) <= 5


def test_articles_filter_by_sentiment(client):
    resp = client.get("/articles", params={"limit": 10, "sentiment": "positivo"})
    assert resp.status_code == 200
    for item in resp.json():
        assert item.get("sentiment_label") == "positivo"


def test_articles_rejects_invalid_sentiment(client):
    resp = client.get("/articles", params={"limit": 10, "sentiment": "empolgado"})
    assert resp.status_code == 422  # validação Pydantic/regex falha


def test_sources_returns_list(client):
    resp = client.get("/sources")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_fii_signals_known_ticker(client, gold_dir):
    """Antes aceitava 200 ou 404 (sempre passava). Agora usa um ticker que EXISTE nos dados."""
    import pandas as pd
    df = pd.read_parquet(gold_dir / "dashboard" / "dashboard_fii_signals.parquet")
    ticker = df["ticker"].iloc[0]
    resp = client.get(f"/fii/{ticker}")
    assert resp.status_code == 200
    assert resp.json()[0]["ticker"] == ticker


def test_fii_similares_returns_top_n(client, gold_dir):
    import pandas as pd
    path = gold_dir / "similarity" / "fii_top5_similares.parquet"
    skip_if_missing(path, "NB09_corpus_similarity.ipynb")
    ticker = pd.read_parquet(path)["ticker_origem"].iloc[0]
    resp = client.get(f"/fii/{ticker}/similares", params={"top_n": 3})
    assert resp.status_code == 200
    data = resp.json()
    assert 1 <= len(data) <= 3 and all(r["rank"] <= 3 for r in data)


def test_fii_similares_unknown_ticker_404(client, gold_dir):
    skip_if_missing(gold_dir / "similarity" / "fii_top5_similares.parquet", "NB09_corpus_similarity.ipynb")
    assert client.get("/fii/ZZZZ99/similares").status_code == 404


@pytest.mark.parametrize("n", [0, 99])
def test_fii_similares_rejects_invalid_top_n(client, gold_dir, n):
    skip_if_missing(gold_dir / "similarity" / "fii_top5_similares.parquet", "NB09_corpus_similarity.ipynb")
    assert client.get("/fii/HGLG11/similares", params={"top_n": n}).status_code == 422


def test_summary_faiss_flag_is_a_real_boolean(client):
    """Regressão do NB07: json default=str gravava a STRING 'False' (verdadeira em Python), e o painel
    mostrava 'Camada 3: Ativa' com o FAISS desligado."""
    resp = client.get("/summary")
    if resp.status_code == 404:
        pytest.skip("api_payload_summary.json não encontrado.")
    assert isinstance(resp.json()["faiss_active"], bool)


def test_fii_signals_unknown_ticker_returns_404(client):
    resp = client.get("/fii/ZZZZ99")
    assert resp.status_code == 404


def test_summary_reports_faiss_state_consistently(client):
    resp = client.get("/summary")
    if resp.status_code == 404:
        pytest.skip("api_payload_summary.json não encontrado.")
    body = resp.json()
    assert "faiss_active" in body
    assert "retrieval_engine" in body
    if body["faiss_active"]:
        assert body["retrieval_engine"] == "hybrid_v2_faiss"
    else:
        assert body["retrieval_engine"] == "hybrid_v1_tfidf_bm25"


@pytest.mark.skipif(
    not (os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY")),
    reason="Nenhuma API key de LLM configurada — /query roda em modo demo.",
)
def test_query_rag_returns_disclaimer(client):
    resp = client.post("/query", params={"question": "Qual FII paga mais dividendos?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "não constitui recomendação de investimento" in body["answer"].lower()


def test_query_returns_friendly_payload_when_llm_is_down(client, monkeypatch):
    """Sem LLM, /query responde 200 com llm_status='unavailable' (nunca 5xx) e ainda traz o contexto."""
    import dashboard.chatbot.groq_client as gc
    monkeypatch.setattr(gc, "retrieve_context", lambda q, k=5: ["Título A", "Título B"])
    monkeypatch.setattr(gc, "chat_safe", lambda *a, **k: {"status": "unavailable", "answer": None,
                                                           "engine": None, "message": gc.FRIENDLY_UNAVAILABLE_MSG})
    resp = client.post("/query", params={"question": "qual fundo paga mais?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["llm_status"] == "unavailable" and body["answer"] is None
    assert body["context_docs"] == ["Título A", "Título B"] and "chave de API" in body["message"]


def test_query_passes_user_key_header_as_override_only_for_known_providers(client, monkeypatch):
    import dashboard.chatbot.groq_client as gc
    seen = []
    monkeypatch.setattr(gc, "retrieve_context", lambda q, k=5: ["T"])
    monkeypatch.setattr(gc, "chat_safe", lambda q, context="", overrides=None:
                        seen.append(overrides) or {"status": "ok", "answer": "A", "engine": "nvidia", "message": None})
    client.post("/query", params={"question": "pergunta longa"}, headers={"X-LLM-Provider": "nvidia", "X-LLM-Key": "abc"})
    client.post("/query", params={"question": "pergunta longa"}, headers={"X-LLM-Provider": "desconhecido", "X-LLM-Key": "abc"})
    assert seen == [{"nvidia": "abc"}, None]
