# Mental Health Chatbot

A full-stack mental health support chatbot built with a React/Vite interface and a FastAPI backend. It combines conversational AI, persistent chat history, user profiles, document knowledge retrieval, episode/pattern memory, and long-term memory, with a benchmark suite under `backend/benchmark/` for evaluating retrieval and memory behavior.

> **Safety notice:** This project is a support and research application, not a replacement for licensed mental health professionals or emergency services.

## Features

- User registration and login with JWT authentication
- Persistent chats, message history, and chat titles
- AI-generated conversational responses
- Context-aware memory using episodes and behavioral patterns
- Long-term personal memory updates
- Document upload and knowledge-base extraction
- Hybrid local knowledge retrieval (Chroma vector search + BM25/RRF) & Web based using tavily api
- React interface with Markdown, GitHub-flavored Markdown, math rendering, and profile views
- Benchmark datasets and saved evaluation reports for RAG and memory components

## Technology Stack

| Area | Technologies |
|---|---|
| Frontend | React 19, Vite, React Router, Axios, Markdown/KaTeX rendering |
| Backend | Python, FastAPI, SQLAlchemy, Pydantic |
| Database | MySQL through PyMySQL |
| Authentication | JWT, bcrypt/passlib |
| AI | Groq-compatible LLM provider, Hugging Face Sentence Transformers |
| Vector search | ChromaDB with BM25 and reciprocal-rank fusion |
| Document processing | Docling, PyMuPDF, python-docx, OCR utilities |

## Repository Structure

```text
.
├── backend/
│   ├── benchmark/                  # Evaluation suites and benchmark results
│   │   ├── datasets/               # Synthetic and frozen benchmark datasets
│   │   ├── results/                # Generated benchmark reports and checkpoints
│   │   ├── tests/                  # Benchmark unit tests
│   │   └── README.md               # Knowledge RAG benchmark documentation
│   ├── knowledge/                  # Knowledge-base source data
│   ├── routers/                    # FastAPI API route modules
│   ├── services/
│   │   └── ai/                     # AI analysis, memory, prompts, and RAG services
│   ├── schemas/                    # Pydantic request/response schemas
│   ├── scripts/                    # Backend utilities
│   ├── vector_db/                  # Local vector database storage
│   ├── database.py                 # SQLAlchemy/MySQL configuration
│   ├── models.py                   # SQLAlchemy models
│   └── main.py                     # FastAPI application entry point
├── frontend/
│   ├── src/
│   │   ├── components/             # Reusable React components
│   │   ├── context/                # React context providers
│   │   ├── hooks/                  # Custom React hooks
│   │   ├── pages/                  # Application pages/routes
│   │   ├── services/               # API client utilities
│   │   └── styles/                 # Styling resources
│   └── package.json
├── IEEE_PAPER/                     # Paper source and related material
├── requirements.txt                # Python dependencies
└── README.md
```

## Benchmark Location

The complete benchmark suite is located at:

- [`backend/benchmark/`](https://github.com/pranavgn12/mental-health-chatbot/tree/main/backend/benchmark)
- Knowledge RAG benchmark: [`backend/benchmark/README.md`](https://github.com/pranavgn12/mental-health-chatbot/blob/main/backend/benchmark/README.md)
- Long-term memory benchmark: [`backend/benchmark/LONG_TERM_MEMORY_BENCHMARK_README.md`](https://github.com/pranavgn12/mental-health-chatbot/blob/main/backend/benchmark/LONG_TERM_MEMORY_BENCHMARK_README.md)
- Offline BGE evaluation: [`backend/benchmark/BGE_OFFLINE_README.md`](https://github.com/pranavgn12/mental-health-chatbot/blob/main/backend/benchmark/BGE_OFFLINE_README.md)

Main benchmark areas include:

| Component | Location | Purpose |
|---|---|---|
| Knowledge RAG | `backend/benchmark/knowledge_rag_benchmark.py` | Evaluates retrieval relevance and generated answers |
| Episode detection | `backend/benchmark/episode_detection_benchmark.py` | Evaluates episode lifecycle decisions |
| Pattern memory | `backend/benchmark/benchmark_pattern_memory.py` | Evaluates recurring pattern detection |
| Long-term memory | `backend/benchmark/long_term_memory_benchmark.py` | Evaluates memory updates and preservation |
| Offline similarity | `backend/benchmark/bge_similarity_offline.py` | Evaluates paragraph similarity without an LLM |
| Datasets | `backend/benchmark/datasets/` | Frozen benchmark inputs |
| Results | `backend/benchmark/results/` | Saved JSON/CSV reports and checkpoints |

### Run benchmark tests

From `backend/`:

```bash
python -m unittest discover -s benchmark/tests -v
```

The benchmark tests use mocked provider and database boundaries where possible and do not require external API tokens.

## Prerequisites

- Python 3.10+
- Node.js 18+
- npm
- MySQL server
- Groq API key for live LLM features
- Optional: CUDA-capable GPU for acceleration

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/pranavgn12/mental-health-chatbot.git
cd mental-health-chatbot
```

### 2. Configure the backend

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

Create `backend/.env` or a `.env` file in the backend working directory:

```env
DB_HOST=localhost
DB_PORT=3306
DB_USER=your_mysql_user
DB_PASSWORD=your_mysql_password
DB_NAME=your_database_name

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

# Optional embedding configuration
KNOWLEDGE_EMBEDDING_DEVICE=cpu
```

Never commit API keys or database passwords to Git.

### 3. Configure and start MySQL

Create an empty MySQL database matching `DB_NAME`. FastAPI's SQLAlchemy initialization can create the configured application tables at startup.

### 4. Start the backend

```bash
cd backend
uvicorn main:app --reload
```

The backend is available at:

- API: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- Health: `http://127.0.0.1:8000/health`

### 5. Start the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

The frontend is typically available at `http://localhost:5173`.

## API Overview

The FastAPI application exposes routers for:

| Prefix | Purpose |
|---|---|
| `/auth` | Registration and authentication |
| `/profile` | User profile data |
| `/chats` | Chat creation and management |
| `/messages` | Message retrieval and AI conversation processing |
| `/memory` | Episodes, patterns, and long-term memory |
| `/documents` | Document upload and knowledge ingestion |

Core utility endpoints include:

- `GET /` — backend status
- `GET /health` — health check
- `GET /me` — authenticated user
- `GET /model` — configured model

Open `/docs` while the backend is running for interactive request and response schemas.

## Development Commands

### Backend

```bash
cd backend
uvicorn main:app --reload
python -m unittest discover -s tests -v
python -m unittest discover -s benchmark/tests -v
```

### Frontend

```bash
cd frontend
npm run dev
npm run build
npm run lint
npm run preview
```

## Configuration Notes

- The frontend is configured to call the backend using the application's API service modules; verify API URLs in `frontend/src/services/` before deployment.
- FastAPI allows CORS only from `http://localhost:5173` by default.
- MySQL connection settings are read from environment variables in `backend/database.py`.
- The LLM provider and model are configured through `backend/services/llm_provider.py`.
- Vector data is stored locally under `backend/vector_db/` and knowledge sources are managed in `backend/knowledge/`.
- Generated benchmark directories contain checkpoints and can be large; review `.gitignore` settings before committing reports.

## Academic Material

The `IEEE_PAPER/` directory contains the associated paper source and supporting assets. Flowchart representations are also available at the repository root in PNG, SVG, and EPS formats.

## Contributing

1. Fork the repository.
2. Create a branch for a focused change.
3. Add or update tests where applicable.
4. Run backend tests and frontend lint/build checks.
5. Open a pull request with a clear summary and reproduction steps.

## License

No license is currently specified in this repository. Add a license file before using or distributing the project in a production or commercial context.
