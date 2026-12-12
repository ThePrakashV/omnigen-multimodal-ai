# OmniGen

**A local-first, CPU-friendly multimodal AI platform: chat, RAG, agents, voice, vision, knowledge graph, workflows, ML and Deep Learning, in one FastAPI + Next.js application.**

OmniGen runs local models through [Ollama](https://ollama.com) and keeps your data on your own machine. It was built in phases on a CPU-only laptop (Ryzen 5 5600H, 16 GB RAM, Windows 11), so every feature is sized for modest hardware. No paid API is required.

---

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Optional components](#optional-components)
- [API](#api)
- [Testing](#testing)
- [Security and privacy](#security-and-privacy)
- [Project layout](#project-layout)
- [Troubleshooting](#troubleshooting)
- [Known limits](#known-limits)

## Features

### Chat, knowledge and agents

| Feature | What it does | Page |
|---|---|---|
| Streaming chat | WebSocket streaming; Ollama by default, optional OpenAI, Gemini and Anthropic | `/chat` |
| RAG and memory | Document upload, FAISS retrieval, short-term and long-term memory, response cache | `/chat` |
| Knowledge graph | Fact extraction, review and approval, graph explorer; approved facts are used in chat | `/knowledge` |
| Agents and tools | LangGraph agents with MCP and UTCP tool calling | `/agents` |
| Multi-model collaboration | Several models work on one question | `/collab` |
| Plugin marketplace | Install local tool plugins with declared permissions | `/plugins` |

### Automation

| Feature | What it does | Page |
|---|---|---|
| Workflow builder | Visual node editor: input, template, condition, LLM, agent, tool, output | `/workflows` |
| Task execution | Plan, approve, run and check multi-step tasks | `/tasks` |
| Personal assistant | Tasks, reminders and a daily brief, by typing or voice | `/assistant` |
| Simulation lab | Grid world (Q-learning), bandit, server queue and agent scenarios with repeatable seeds | `/simulation` |

### Voice, vision and multimodal

| Feature | What it does | Page |
|---|---|---|
| Voice control | "Hey OmniGen" wake phrase, Silero VAD, Whisper speech-to-text, Piper text-to-speech | `/voice`, `/assistant` |
| Vision | YOLO object detection and basic image operations | `/vision` |
| Image generation | ComfyUI behind the backend (optional) | `/images` |
| Multimodal studio | Scene facts, video sampling, cross-modal checks | `/multimodal` |

### Data science and reasoning

| Feature | What it does | Page |
|---|---|---|
| Data analysis | CSV profiling: statistics, histograms, correlations | `/data` |
| ML Lab | scikit-learn training with job queue and MLflow history | `/ml-lab` |
| Deep Learning Studio | ANN, CNN, RNN, LSTM and a small Transformer; ONNX export | `/dl-studio` |
| Model registry | Register and compare model versions | `/models` |
| Symbolic reasoning | Rule engine, planner, scheduler, decision engine | `/reasoning` |
| Neuro-symbolic and causal AI | Causal graph, Bayes net, evidence-capped confidence | `/neurosymbolic` |

### Platform

| Feature | What it does | Page |
|---|---|---|
| Multi-user workspaces | Owner / editor / viewer roles; shared notes, rule sets and workflow copies; activity log | `/workspaces` |
| Security and privacy | Prompt-injection checks, tool approvals, rate limits, audit trail, data export and delete | `/security` |
| Admin overview | Service health and usage (admin only) | `/admin` |
| Installable app | PWA install and a one-command Windows launcher | |

## Architecture

```mermaid
flowchart LR
    U[Browser / PWA<br/>Next.js :3000] -->|REST + WebSocket| B[FastAPI :8000]
    B --> P[(PostgreSQL<br/>users, tasks, workflows, workspaces)]
    B --> R[(Redis :6380<br/>cache, chat history)]
    B --> O[Ollama :11434<br/>LLM + embeddings]
    B --> F[(Local files<br/>FAISS, datasets, MLflow)]
    B -.optional.-> C[ComfyUI :8188]
    B -.optional.-> M[Prometheus + Grafana]
```

## Tech stack

| Layer | Tools |
|---|---|
| Backend | Python 3.11, FastAPI, WebSocket, SQLAlchemy, Pydantic |
| Frontend | Next.js 16, React 19, TypeScript, Tailwind CSS 4 |
| Data | PostgreSQL 16, Redis 7, FAISS |
| AI | Ollama, LangGraph, Ultralytics YOLO, faster-whisper, Piper, Silero VAD, spaCy |
| ML | scikit-learn, PyTorch, ONNX Runtime, MLflow |
| Operations | Docker Compose, Prometheus, Grafana, OpenTelemetry (opt-in) |

## Getting started

The commands below are for Windows CMD, the platform OmniGen is developed on.

### 1. Requirements

- Python 3.11
- Node.js 20.9 or newer
- Docker Desktop (PostgreSQL and Redis)
- [Ollama](https://ollama.com), installed natively

### 2. Clone and pull the models

```cmd
git clone https://github.com/ThePrakashV/omnigen-multimodal-ai.git
cd omnigen-multimodal-ai
ollama pull llama3.2:3b
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
```

### 3. Backend setup

```cmd
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
copy .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(32))"
notepad .env
```

In `.env`:

1. Paste the generated value into `SECRET_KEY`.
2. Set a password in `POSTGRES_PASSWORD`, and the same password inside `DATABASE_URL`.
3. Set `ADMIN_EMAIL` to your own email.

### 4. Start the services and the backend

Run these inside `backend`, where `docker-compose.yml` and `.env` are:

```cmd
docker compose up -d
uvicorn src.main:app --reload
```

Database tables are created automatically on the first start.

### 5. Start the frontend

In a second terminal, from the project root:

```cmd
cd frontend
npm install
npm run dev
```

Open http://localhost:3000 and register. **Register the `ADMIN_EMAIL` address first:** whoever registers it gets the admin role.

### 6. Check the stack

```cmd
cd backend
venv\Scripts\activate
python -m src.ops.run_check
```

It checks each service and prints PASS, FAIL or SKIP with a final `RESULT` line.

### Daily start (Windows)

After the one-time setup, one command from the project root starts Docker services, backend and frontend, then opens the browser:

```cmd
start_omnigen.cmd
```

Use `start_omnigen.cmd build` after a `git pull` to rebuild the frontend.

## Configuration

All settings come from `backend\.env`. The full list with defaults is in `backend/src/core/config.py`.

| Setting | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | required | PostgreSQL connection |
| `SECRET_KEY` | required, 32+ characters | Signs login tokens |
| `ADMIN_EMAIL` | `admin@omnigen.com` | Account that becomes admin |
| `REDIS_URL` | `redis://127.0.0.1:6380/0` | Cache and short-term memory |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama server |
| `OLLAMA_MODEL` | `llama3.2:3b` | Main chat model |
| `SECURITY_MODE` | `flag` | `off`, `flag` or `block` |
| `CORS_ORIGINS` | `http://localhost:3000` | Allowed frontend origins |

Cloud providers stay disabled until both the API key and the model name are set, for example `OPENAI_API_KEY` and `OPENAI_MODEL`.

The frontend calls `http://127.0.0.1:8000` by default. To change it, set `NEXT_PUBLIC_API_URL` in `frontend\.env.local`.

## Optional components

Model weights are not stored in the repository. Run these inside `backend` with the virtual environment active.

| Feature | Setup |
|---|---|
| Speech-to-text | `python -c "from faster_whisper import download_model; download_model('base', output_dir='models/whisper-base')"` |
| Text-to-speech | `python -m piper.download_voices --download-dir models\piper en_US-lessac-medium` |
| Object detection | `python -c "from ultralytics import YOLO; YOLO('models/yolov8n.pt')"` |
| Image generation | See [Image generation with ComfyUI](#image-generation-with-comfyui) |
| Monitoring | Add `GRAFANA_ADMIN_PASSWORD` to `.env`, then `docker compose -f docker-compose.monitoring.yml up -d` (Grafana on http://localhost:3001) |

The microphone works on `http://localhost:3000`. Headphones are recommended so the speaker output does not trigger the wake phrase.

### Image generation with ComfyUI

ComfyUI is a separate server with its own virtual environment. OmniGen only talks to it over HTTP and WebSocket. The `ComfyUI/` folder is git-ignored.

**1. Install** (from the project root, with the backend environment not active):

```cmd
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision torchaudio
pip install -r requirements.txt
```

ComfyUI's own documentation recommends Python 3.13, with 3.12 as a fallback. If the requirements fail to install on your Python version, create the `venv` with one of those.

**2. Download the model** (about 5.2 GB):

```cmd
curl -L -o models\checkpoints\sd_turbo.safetensors https://huggingface.co/stabilityai/sd-turbo/resolve/main/sd_turbo.safetensors
```

SD-Turbo has its own license. Check https://stability.ai/license before any commercial use.

**3. Start ComfyUI on CPU** and keep the window open:

```cmd
python main.py --cpu --port 8188
```

**4. Check:** open http://127.0.0.1:8188, then the OmniGen `/images` page. Enter a prompt and generate with the default settings.

Next time, only these are needed:

```cmd
cd ComfyUI
venv\Scripts\activate
python main.py --cpu --port 8188
```

On a CPU the first image is slow because the model has to load. Close other heavy programs, since the model needs several GB of RAM. To use another checkpoint or address, set `COMFY_CHECKPOINT` or `COMFY_BASE_URL` in `backend\.env`.

## API

Interactive documentation is at http://127.0.0.1:8000/docs while the backend runs. All routes are under `/api/v1`; most need a login token.

| Group | Prefix |
|---|---|
| Auth and users | `/auth`, `/users` |
| Chat and knowledge | `/chat`, `/conversations`, `/documents`, `/rag`, `/memories`, `/knowledge` |
| Agents and automation | `/agents`, `/collab`, `/plugins`, `/workflows`, `/tasks`, `/assistant`, `/simulations` |
| Media | `/vision`, `/images`, `/speech`, `/audio`, `/tts`, `/voice`, `/multimodal` |
| ML and reasoning | `/analysis`, `/ml`, `/dl`, `/models`, `/reasoning`, `/neurosym` |
| Platform | `/workspaces`, `/security`, `/admin`, `/health` |

## Testing

```cmd
cd backend
venv\Scripts\activate
pytest -q

cd ..\frontend
npx tsc --noEmit
npm run lint
npm run build
```

The backend suite has more than 2,000 tests. They use an in-memory SQLite database and a fake Redis, so your real data is not touched. A few tests skip when an optional component is missing.

Browser smoke tests are opt-in and need both servers running. Run them from `backend`:

```cmd
playwright install chromium
set OMNIGEN_E2E=1
python -m pytest e2e -q
```

## Security and privacy

- Passwords are hashed with bcrypt; sessions use expiring JWT access tokens.
- `SECURITY_MODE=flag` (default) enforces size and rate limits and logs suspicious input. `block` also refuses likely prompt injections and asks for approval before sensitive tool calls.
- Each user sees only their own data. Workspaces share copies with invited members only.
- The `/security` page exports or deletes your data. Memories, documents, DL Studio exports, training history and the audit trail are kept.
- Voice biometrics is experimental, needs consent, and does not protect login.
- Never commit `.env`, API keys or tokens.

OmniGen is built for local use. Review it (HTTPS, secrets, `block` mode, database backups and migrations) before exposing it to a network.

## Project layout

```
omnigen-multimodal-ai/
├── backend/
│   ├── src/              # API routes, services, AI, ML, voice, security
│   ├── tests/            # pytest suite
│   ├── e2e/              # browser smoke tests
│   ├── plugins/          # local tool plugins
│   ├── observability/    # Prometheus and Grafana config
│   ├── eval_reports/     # saved RAG and agent evaluation results
│   ├── docker-compose.yml
│   └── requirements.txt
├── frontend/
│   └── src/              # app pages, components, hooks, API clients
└── start_omnigen.cmd
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Backend stops at start with a settings error | `SECRET_KEY` is missing or shorter than 32 characters, or `DATABASE_URL` is missing |
| "Database is unavailable" | Start Docker Desktop, then `docker compose up -d` in `backend` |
| Chat does not answer | Start Ollama and check `ollama list` |
| "Speech model not found" | Run the speech-to-text command under [Optional components](#optional-components) |
| "Voice model not found" | Run the text-to-speech command |
| "ComfyUI is not reachable" | Start ComfyUI (step 3 of the ComfyUI section) |
| "Checkpoint ... was not found" | Put `sd_turbo.safetensors` in `ComfyUI\models\checkpoints`, then restart ComfyUI |
| First answer is very slow | Normal on CPU while the model loads |
| Port 6380 or 5432 already in use | Change the host port in `docker-compose.yml` and the matching URL in `.env` |

## Known limits

- Small local models on CPU: answers are slower and weaker than large hosted models.
- No database migration tool yet; new tables are created at startup, but changes to existing tables are not applied.
- Reminders appear only while the `/assistant` page is open.
- Workspaces refresh by polling, and have no email invitations or ownership transfer.
- The `/reasoning` and `/neurosymbolic` language-model routes do not yet run the prompt-injection screen.

## Author

**Prakash V**, AI Engineer and Full Stack Developer
GitHub: [@ThePrakashV](https://github.com/ThePrakashV)
