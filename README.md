# Document Analysis Agent

AI-powered document analysis agent built with LangGraph and Groq LLM.

## Features

- **Q&A** — Ask questions about any document in Turkish or English
- **Summarize** — Structured summary with key topics and conclusions
- **Key Points** — Extract dates, numbers, entities, and action items

## Tech Stack

| Component | Technology |
|---|---|
| Agent Framework | LangGraph |
| LLM | Groq — Llama 3.1 8B |
| RAG Pipeline | LangChain |
| Vector Store | FAISS |
| Embeddings | sentence-transformers (multilingual) |
| UI | Streamlit |

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

Get a free Groq API key at [console.groq.com](https://console.groq.com)

## Author

Abdullah Baran — [github.com/vixere0](https://github.com/vixere0)
