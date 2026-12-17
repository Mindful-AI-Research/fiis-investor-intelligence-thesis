# Testes

`pip install pytest numpy pandas pyarrow scipy scikit-learn rank-bm25 fastapi httpx pydantic plotly requests streamlit==1.54.0` e depois `python -m pytest tests -q` na raiz.
Testes que dependem de dados gerados pelos notebooks são **pulados** (não falham) quando o artefato não existe.

| Arquivo | O que cobre | Precisa de dados? |
|---|---|---|
| `test_syntax.py` | todo `.py` compila; notebooks são JSON válido com código sintaticamente correto | não |
| `test_governance_compliance.py` | autoria, Docker, `privado/`, contagem de fontes (20) nos READMEs | não |
| `test_llm_fallback_chain.py` | Groq/Gemini/NVIDIA/OpenRouter/Ollama, `LLM_ORDER`, chave do usuário (BYOK), `chat_safe`, HTTP real contra servidor falso | não |
| `test_dashboard_llm_ui.py` | painel (AppTest): abre sem `secrets.toml` e mostra aviso amigável sem LLM | NB07 |
| `test_notebook_logic.py` | contexto negativo (NB03), léxico 76 termos (NB05), fórmula do MI Score (NB06), regra n<3 (NB09) | parte |
| `test_bronze_schema.py` | contrato de 17 campos, SHA-256, `published_at=None` em scraping | NB01 |
| `test_silver_quality_gates.py` | 3 gates e contagens monotônicas | NB02 |
| `test_hybrid_retrieval_weights.py` | pesos 0,20/0,30/0,50 e degradação para 0,40/0,60 | NB00/NB04 |
| `test_api_endpoints.py` | rotas da API, incluindo `/fii/{ticker}/similares` e o booleano `faiss_active` | NB07/NB09 |

`nb_utils.py` carrega só as definições puras dos notebooks (funções, constantes e `re.compile`) para testá-las sem executar Spark.

