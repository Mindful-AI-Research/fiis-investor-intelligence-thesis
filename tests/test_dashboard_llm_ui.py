"""Simula o painel de verdade (streamlit.testing.AppTest) com o LLM indisponível: o painel abre (inclusive
SEM .streamlit/secrets.toml), não levanta exceção, e mostra o aviso «insira sua chave de API»."""
import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")


def test_chatbot_shows_friendly_info_when_llm_is_down(project_root, gold_dir, monkeypatch):
    if not (gold_dir / "dashboard" / "dashboard_articles.parquet").exists():
        pytest.skip("sem dados do painel (rode NB07).")
    import dashboard.chatbot.groq_client as gc
    for v in ("GROQ_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY", "OPENROUTER_API_KEY", "API_BASE_URL"):
        monkeypatch.delenv(v, raising=False)

    def down(*a, **k):
        raise RuntimeError("indisponível")
    for n in ("_chat_groq", "_chat_gemini", "_chat_ollama", "_chat_openai_compat"):
        monkeypatch.setattr(gc, n, down)
    monkeypatch.setattr(gc, "retrieve_context", lambda q, k=5: ["Título de teste"])

    at = st_testing.AppTest.from_file(str(project_root / "dashboard" / "Home.py"), default_timeout=60).run()
    assert not at.exception, f"o painel quebrou ao carregar: {at.exception}"   # regressão: st.secrets sem secrets.toml
    at.text_area[0].set_value("Qual FII paga mais dividendos?").run()
    [b for b in at.button if "Enviar" in b.label][0].click().run()
    assert not at.exception
    assert "chave de API" in " ".join(i.value for i in at.info), "deveria mostrar o aviso amigável de chave de API"
    assert not [e for e in at.error if "Traceback" in e.value or "RuntimeError" in e.value]
