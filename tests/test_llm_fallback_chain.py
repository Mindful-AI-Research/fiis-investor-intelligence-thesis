"""Cadeia de geração Groq -> Gemini -> Ollama (dashboard/chatbot/groq_client.py), com mocks:
nenhum teste chama rede, chave de API ou modelo."""
import importlib

import pytest

gc = importlib.import_module("dashboard.chatbot.groq_client")


def _boom(*a, **k):
    raise RuntimeError("indisponível")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for v in ("GROQ_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY", "OPENROUTER_API_KEY", "LLM_ORDER"):
        monkeypatch.delenv(v, raising=False)


def test_groq_answers_first_without_calling_fallbacks(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setattr(gc, "_chat_groq", lambda *a, **k: "RESP-GROQ")
    monkeypatch.setattr(gc, "_chat_gemini", _boom)
    monkeypatch.setattr(gc, "_chat_ollama", _boom)
    out = gc.chat("pergunta", context="ctx")
    assert "RESP-GROQ" in out and gc.DISCLAIMER in out and "fallback" not in out.lower()


def test_falls_back_to_gemini_and_says_so(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x"); monkeypatch.setenv("GEMINI_API_KEY", "y")
    monkeypatch.setattr(gc, "_chat_groq", _boom)
    monkeypatch.setattr(gc, "_chat_gemini", lambda *a, **k: "RESP-GEMINI")
    monkeypatch.setattr(gc, "_chat_ollama", _boom)
    out = gc.chat("pergunta")
    assert "RESP-GEMINI" in out and "Gemini" in out and gc.DISCLAIMER in out


def test_falls_back_to_ollama_and_says_so(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x"); monkeypatch.setenv("GEMINI_API_KEY", "y")
    monkeypatch.setattr(gc, "_chat_groq", _boom); monkeypatch.setattr(gc, "_chat_gemini", _boom)
    monkeypatch.setattr(gc, "_chat_ollama", lambda *a, **k: "RESP-OLLAMA")
    out = gc.chat("pergunta")
    assert "RESP-OLLAMA" in out and "Ollama" in out and gc.DISCLAIMER in out


def test_ollama_runs_even_without_any_api_key(monkeypatch):
    monkeypatch.setattr(gc, "_chat_ollama", lambda *a, **k: "RESP-LOCAL")
    assert "RESP-LOCAL" in gc.chat("pergunta")


def test_all_engines_down_returns_error_with_disclaimer(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x"); monkeypatch.setenv("GEMINI_API_KEY", "y")
    for n in ("_chat_groq", "_chat_gemini", "_chat_ollama"):
        monkeypatch.setattr(gc, n, _boom)
    out = gc.chat("pergunta")
    assert "[ERRO]" in out and gc.DISCLAIMER in out


def test_demo_mode_without_keys_and_without_ollama(monkeypatch):
    monkeypatch.setattr(gc, "_chat_ollama", _boom)
    out = gc.chat("pergunta", context="CTX-RAG")
    assert "MODO DEMO" in out and "CTX-RAG" in out and gc.DISCLAIMER in out


def test_llm_order_env_puts_ollama_first(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x"); monkeypatch.setenv("LLM_ORDER", "ollama,groq,gemini")
    monkeypatch.setattr(gc, "_chat_ollama", lambda *a, **k: "RESP-LOCAL-PRIMEIRO")
    monkeypatch.setattr(gc, "_chat_groq", _boom)   # se fosse chamado, o teste falharia ao usar o resultado errado
    out = gc.chat("pergunta")
    assert "RESP-LOCAL-PRIMEIRO" in out and "Ollama" in out and gc.DISCLAIMER in out


def test_invalid_llm_order_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x"); monkeypatch.setenv("LLM_ORDER", "foo,bar")
    monkeypatch.setattr(gc, "_chat_groq", lambda *a, **k: "RESP-GROQ-PADRAO")
    assert "RESP-GROQ-PADRAO" in gc.chat("pergunta")


# ---------- NVIDIA / OpenRouter (API compatível com OpenAI) ----------
def test_nvidia_used_when_it_is_the_only_key(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    monkeypatch.setattr(gc, "_chat_openai_compat", lambda *a, **k: "RESP-NV")
    monkeypatch.setattr(gc, "_chat_ollama", _boom)
    out = gc.chat("pergunta")
    assert "RESP-NV" in out and "NVIDIA" in out and gc.DISCLAIMER in out


def test_openrouter_after_nvidia_fails(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "k"); monkeypatch.setenv("OPENROUTER_API_KEY", "k2")
    calls = []

    def fake(user_message, system_prompt, api_key, base_url, model, timeout=60):
        calls.append(base_url)
        if "nvidia" in base_url:
            raise RuntimeError("429")
        return "RESP-OR"
    monkeypatch.setattr(gc, "_chat_openai_compat", fake)
    monkeypatch.setattr(gc, "_chat_ollama", _boom)
    out = gc.chat("pergunta")
    assert "RESP-OR" in out and "OpenRouter" in out and len(calls) == 2


def test_empty_answer_counts_as_failure_and_falls_back(monkeypatch):
    """Modelo de raciocínio pode esgotar max_tokens e devolver vazio: deve cair para o próximo motor."""
    monkeypatch.setenv("GROQ_API_KEY", "x"); monkeypatch.setenv("GEMINI_API_KEY", "y")
    monkeypatch.setattr(gc, "_chat_groq", lambda *a, **k: "   ")
    monkeypatch.setattr(gc, "_chat_gemini", lambda *a, **k: "RESP-GEMINI")
    assert "RESP-GEMINI" in gc.chat("pergunta")


def test_user_key_override_byok_without_env(monkeypatch):
    monkeypatch.setattr(gc, "_chat_openai_compat", lambda *a, **k: "RESP-BYOK")
    monkeypatch.setattr(gc, "_chat_ollama", _boom)
    out = gc.chat("pergunta", overrides={"nvidia": "chave-do-usuario"})
    assert "RESP-BYOK" in out


def test_default_ollama_model_fits_8gb_macs(monkeypatch):
    seen = {}
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.setattr(gc, "_chat_ollama", lambda msg, sp, url, model: seen.setdefault("model", model) and "OK")
    gc.chat("pergunta")
    assert seen["model"] == "qwen2.5:3b"


# ---------- chat_safe: nunca levanta, nunca devolve texto de erro técnico ----------
def test_chat_safe_unavailable_is_friendly(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    for n in ("_chat_groq", "_chat_gemini", "_chat_ollama", "_chat_openai_compat"):
        monkeypatch.setattr(gc, n, _boom)
    res = gc.chat_safe("pergunta", context="ctx")
    assert res["status"] == "unavailable" and res["answer"] is None
    assert "chave de API" in res["message"]
    assert "Traceback" not in res["message"] and "[ERRO]" not in res["message"]


def test_chat_safe_never_raises_even_if_internals_break(monkeypatch):
    monkeypatch.setattr(gc, "_run_engines", _boom)
    res = gc.chat_safe("pergunta")
    assert res["status"] == "unavailable" and res["message"] == gc.FRIENDLY_UNAVAILABLE_MSG


def test_chat_safe_ok_includes_disclaimer(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setattr(gc, "_chat_groq", lambda *a, **k: "RESP")
    res = gc.chat_safe("pergunta")
    assert res["status"] == "ok" and gc.DISCLAIMER in res["answer"] and res["engine"] == "groq"


# ---------- caminho HTTP real do cliente compatível com OpenAI (servidor local falso) ----------
def _fake_server(payload, status=200):
    import json, threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(status); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def test_openai_compat_http_roundtrip():
    srv, seen = _fake_server({"choices": [{"message": {"content": "RESPOSTA-REAL"}}]})
    try:
        out = gc._chat_openai_compat("oi", "sistema", "chave-x", f"http://127.0.0.1:{srv.server_port}/v1", "modelo-y")
    finally:
        srv.shutdown()
    assert out == "RESPOSTA-REAL"
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer chave-x"
    assert seen["body"]["model"] == "modelo-y" and seen["body"]["messages"][1]["content"] == "oi"


@pytest.mark.parametrize("payload", [{"choices": [{"message": {"content": None}}]}, {"choices": []}, {}])
def test_openai_compat_empty_content_raises(payload):
    srv, _ = _fake_server(payload)
    try:
        with pytest.raises(ValueError):
            gc._chat_openai_compat("oi", "s", "k", f"http://127.0.0.1:{srv.server_port}/v1", "m")
    finally:
        srv.shutdown()
