# OmniGen

**A local-first, multimodal AI platform: chat, RAG, voice, vision, reasoning, ML Lab and Deep Learning Studio in one FastAPI + Next.js app.**

OmniGen is built phase by phase on a CPU-only laptop (Ryzen 5 5600H, 16 GB RAM). It runs local models through Ollama and keeps your data on your machine.

---

## Features

| Area | What it does |
|---|---|
| Chat and LLM | Streaming chat over WebSocket, multiple LLM providers, local Ollama models |
| RAG and memory | Document retrieval with embeddings, long-term memory |
| Vision and image | Image understanding, ComfyUI image generation |
| Speech | Whisper speech-to-text, Piper text-to-speech |
| Voice control | "Hey OmniGen" wake phrase, Silero VAD, voice WebSocket, `/assistant` page |
| Reasoning and symbolic AI | Rule engine, STRIPS planner, scheduler, decision engine, `/reasoning` page |
| Neuro-symbolic and causal AI | Causal graph, Bayes net, evidence-capped confidence, `/neurosymbolic` page |
| Scene and multimodal | YOLO detections to scene facts, video sampling, cross-modal checks, `/multimodal` page |
| ML Lab | CSV upload and validation, preprocessing, 13 scikit-learn algorithms, job queue, MLflow history, `/ml-lab` page |
| Deep Learning Studio | ANN, CNN, RNN, LSTM, tiny Transformer, cancelable training queue, ONNX export, `/dl-studio` page |
| Agents and tools | LangGraph agents, MCP / UTCP tool calling |
| MLOps | MLflow, DVC, ONNX, evaluation suite |
| Observability | Prometheus metrics, Grafana, opt-in OpenTelemetry, admin overview |

## Tech stack

- **Backend:** Python 3.11, FastAPI, WebSocket, PostgreSQL, Redis
- **Frontend:** Next.js 16, React 19, TypeScript, Tailwind CSS 4
- **AI:** Ollama (llama3.2:3b, qwen2.5:1.5b, nomic-embed-text), Whisper, Piper, Silero VAD, YOLO, scikit-learn, PyTorch, ONNX Runtime, LangGraph
- **Ops:** Docker (PostgreSQL, Redis), MLflow, DVC, Prometheus, Grafana

## Project layout

```
omnigen/
├── backend/        # FastAPI app (routes, services, ML, voice, reasoning, ops)
├── frontend/       # Next.js app (pages, components, hooks)
├── docs/           # Phase documents and code maps
├── docker-compose.yml
└── README.md
```

> Adjust the folder names above if your layout differs.

## Getting started

### Requirements

- Windows 10/11 (developed here), Python 3.11, Node.js 20+
- Docker Desktop (PostgreSQL and Redis)
- [Ollama](https://ollama.com) installed natively

### 1. Models

```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
```

### 2. Services

```bash
docker compose up -d
```

### 3. Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then fill in your own values
uvicorn src.main:app --reload
```

### 4. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000.

### 5. Check everything

```bash
python src\ops\run_check.py
```

It runs GET checks on every service and prints PASS / FAIL / SKIP with a final RESULT line.

## Testing

```bash
cd backend
pytest
```

## Hardware notes

Built and tested on CPU only. Small local models are used on purpose, so expect slower answers than a GPU setup.

## Status

Built in phases. Each phase has its own document with what was built, what was verified, and what was not verified. See `docs/`.

## Security

- Never commit `.env`, API keys or tokens. Use `.env.example` as the template.
- Voice biometrics, if enabled, are consent-only.

## License

Add a license of your choice (MIT is common for personal projects).

## Author

**Prakash V** — AI Engineer and Full Stack Developer
GitHub: [@ThePrakashV](https://github.com/ThePrakashV)
