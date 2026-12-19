# LangChain Crash Course (Hands-on)

Practical version of the "LangChain Full Crash Course - AI Agents in Python" topics (NeuralNine).
Built with the LangChain v1 API and Groq (RAG uses local embeddings). Each file is small and self-contained.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then put your Groq key inside
```

## Files
| File | Topic |
|---|---|
| 01_simple_agent.py | Simple agent with a tool |
| 02_model_inference.py | Standalone model, conversations, streaming |
| 03_streaming_agent.py | Streaming from an agent |
| 04_advanced_agent.py | Context, memory, structured output |
| 05_multimodal.py | Text + image input |
| 06_rag.py | Embeddings, vector store, retrieval |
| 07_dynamic_system_prompt.py | Dynamic system prompt |
| 08_dynamic_model.py | Dynamic model choice |
| 09_custom_middleware.py | Custom middleware |
| 10_builtin_middleware.py | Built-in middleware |
| config.py | Model names (change here if a model is removed) |
| list_models.py | Lists models your key can use |

Run any file with `python 01_simple_agent.py`.
