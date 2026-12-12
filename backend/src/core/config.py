from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All app settings are loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8-sig",
        extra="ignore",
    )

    app_name: str = "OmniGen"
    app_env: str = "development"
    app_version: str = "0.1.0"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000"

    # Database
    database_url: str

    # Security (SECRET_KEY has no default on purpose: app refuses to start without it)
    secret_key: str = Field(min_length=32)
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    admin_email: str = "admin@omnigen.com"

    # WebSocket
    ws_heartbeat_interval_seconds: float = Field(default=20.0, gt=0)
    ws_max_connections_per_user: int = Field(default=5, ge=1)
    ws_max_message_bytes: int = Field(default=65536, ge=1)

    # LLM: general
    default_llm_provider: str = "ollama"

    # LLM: Ollama (primary, local, free)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_fallback_model: str = "qwen2.5:1.5b"
    ollama_connect_timeout_seconds: float = Field(default=5.0, gt=0)
    # CPU-only laptop: first token can take a while (model loading), so keep this generous
    ollama_read_timeout_seconds: float = Field(default=120.0, gt=0)
    # Phase 25C: optional speed settings. Empty / 0 = not sent, Ollama uses its own default.
    # Set them only after measuring (python -m src.research.experiments).
    ollama_num_ctx: int = Field(default=0, ge=0, le=32768)
    ollama_num_thread: int = Field(default=0, ge=0, le=64)
    # How long the model stays in memory after a call: "30m", "2h", -1 (always), 0 (unload)
    ollama_keep_alive: str = Field(default="", pattern=r"^(|-1|\d+(s|m|h)?)$")

    # LLM: optional cloud providers. Disabled until BOTH key and model are set in .env.
    # Model names change over time, so there are no defaults: check each provider's docs.
    openai_api_key: SecretStr = SecretStr("")
    openai_model: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    anthropic_api_key: SecretStr = SecretStr("")
    anthropic_model: str = ""
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_max_tokens: int = Field(default=1024, ge=1)

    # RAG (Phase 6). Defaults are tuned for a CPU-only 16 GB laptop.
    # rag_data_dir is relative to the folder you start the server from (omnigen\backend).
    rag_data_dir: str = "data/rag"
    ollama_embed_model: str = "nomic-embed-text"
    rag_max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    rag_max_documents_per_user: int = Field(default=20, ge=1)
    rag_max_chars: int = Field(default=1_000_000, ge=1)
    rag_max_chunks: int = Field(default=1500, ge=1)
    rag_chunk_size: int = Field(default=1000, ge=100)
    rag_chunk_overlap: int = Field(default=150, ge=0)
    rag_top_k: int = Field(default=4, ge=1, le=10)
    rag_embed_batch_size: int = Field(default=16, ge=1)

    # Redis (Phase 7). Host port is 6380 because 6379 is used by another program on this laptop.
    redis_url: str = "redis://127.0.0.1:6380/0"
    redis_socket_timeout_seconds: float = Field(default=2.0, gt=0)

    # Short-term memory (server-side chat history in Redis)
    stm_ttl_seconds: int = Field(default=86400, ge=60)
    stm_max_messages: int = Field(default=50, ge=2)

    # CAG: response cache
    cag_enabled: bool = True
    cag_ttl_seconds: int = Field(default=3600, ge=60)
    cag_max_chars: int = Field(default=20000, ge=1)

    # Long-term memory (Phase 7B). Raise MEM_MIN_SCORE if unrelated memories show up,
    # lower it if related memories are missed.
    mem_max_per_user: int = Field(default=200, ge=1)
    mem_top_k: int = Field(default=3, ge=1, le=10)
    mem_min_score: float = Field(default=0.45, ge=-1.0, le=1.0)

    # Vision (Phase 8). vision_model_path is relative to the folder you start the server
    # from (omnigen\backend). Weights are never downloaded automatically at request time.
    vision_model_path: str = "models/yolov8n.pt"
    vision_conf: float = Field(default=0.25, ge=0.01, le=0.99)
    vision_imgsz: int = Field(default=640, ge=32, le=1280)
    vision_max_det: int = Field(default=100, ge=1, le=300)
    vision_max_upload_bytes: int = Field(default=5 * 1024 * 1024, ge=1)
    vision_max_pixels: int = Field(default=25_000_000, ge=1)

    # Image generation (Phase 9). ComfyUI runs as a separate server (D:\project\omnigen\ComfyUI).
    # The backend only talks to it over HTTP + WebSocket. image_data_dir is relative to
    # omnigen\backend (git-ignored, because data/ is in .gitignore).
    comfy_base_url: str = "http://127.0.0.1:8188"
    comfy_checkpoint: str = "sd_turbo.safetensors"
    comfy_sampler: str = "euler"
    comfy_scheduler: str = "normal"
    comfy_connect_timeout_seconds: float = Field(default=5.0, gt=0)
    comfy_http_timeout_seconds: float = Field(default=30.0, gt=0)
    # CPU-only: the first run also loads a 5 GB model, so keep this generous
    comfy_job_timeout_seconds: float = Field(default=900.0, gt=0)
    comfy_poll_interval_seconds: float = Field(default=3.0, gt=0)
    image_data_dir: str = "data/images"
    image_min_size: int = Field(default=256, ge=64)
    image_max_size: int = Field(default=768, ge=64)
    image_size_step: int = Field(default=64, ge=8)
    image_default_steps: int = Field(default=2, ge=1)
    image_max_steps: int = Field(default=10, ge=1)
    image_default_cfg: float = Field(default=1.0, ge=0.0, le=20.0)
    image_max_active_jobs_per_user: int = Field(default=2, ge=1)
    image_max_queue: int = Field(default=10, ge=1)
    image_max_jobs_kept_per_user: int = Field(default=30, ge=1)
    image_max_download_bytes: int = Field(default=20 * 1024 * 1024, ge=1)

    # Monitoring (Phase 16). METRICS_ENABLED=false removes /metrics and the request middleware.
    metrics_enabled: bool = True
    # Each admin-overview health check (database, Redis, Ollama, ComfyUI) gets this many seconds
    monitor_check_timeout_seconds: float = Field(default=2.0, gt=0)
    # OpenTelemetry tracing is opt-in. Spans are written to a local JSON-lines file.
    otel_enabled: bool = False
    otel_trace_file: str = "logs/traces.jsonl"

    # Voice / TTS (Phase 18). tts_voice_dir is relative to omnigen\backend (models/ is
    # git-ignored). Voice files are never downloaded at request time:
    # use python -m piper.download_voices --download-dir models\piper <voice name>
    tts_voice_dir: str = "models/piper"
    tts_default_voice: str = "en_US-lessac-medium"
    tts_max_chars: int = Field(default=2000, ge=1)

    # ML Research Laboratory (Phase 23). ml_data_dir is relative to omnigen\backend
    # (data/ is git-ignored). Small datasets only: this is a CPU-only laptop.
    ml_data_dir: str = "data/ml"
    ml_max_upload_bytes: int = Field(default=5 * 1024 * 1024, ge=1)
    ml_max_rows: int = Field(default=10_000, ge=10)
    ml_max_columns: int = Field(default=50, ge=2)
    ml_max_datasets_per_user: int = Field(default=20, ge=1)
    # Training jobs (Phase 23D): one runs at a time, the others wait in a queue
    ml_max_active_jobs_per_user: int = Field(default=2, ge=1)
    ml_max_queue: int = Field(default=10, ge=1)
    ml_max_jobs_kept_per_user: int = Field(default=30, ge=1)
    # MLflow experiment of the ML Lab (same local store as Phase 15, another experiment)
    ml_mlflow_experiment: str = "omnigen-ml-lab"

    # Deep Learning Studio (Phase 24). dl_data_dir is relative to omnigen\backend
    # (data/ is git-ignored). Small networks and small datasets only: CPU-only laptop.
    dl_data_dir: str = "data/dl"
    # torch threads while training: 4 of the 6 cores, so the UI and Ollama stay responsive
    dl_torch_threads: int = Field(default=4, ge=1, le=64)
    dl_max_epochs: int = Field(default=30, ge=1)
    dl_max_batch_size: int = Field(default=256, ge=1)
    dl_max_params: int = Field(default=500_000, ge=1000)
    # Training jobs (Phase 24C): one runs at a time, the others wait in a queue
    dl_max_active_jobs_per_user: int = Field(default=2, ge=1)
    dl_max_queue: int = Field(default=10, ge=1)
    dl_max_jobs_kept_per_user: int = Field(default=30, ge=1)
    # MLflow experiment of the Deep Learning Studio (same local store, another experiment)
    dl_mlflow_experiment: str = "omnigen-dl-studio"

    # AI security (Phase 26). SECURITY_MODE:
    #   off   = nothing is checked (development only)
    #   flag  = default: the total-size limit and the rate limit are enforced, everything
    #           else is only counted and logged
    #   block = client "system" messages are removed, likely prompt injections refused,
    #           sensitive tools need the user's approval
    # A wrong value stops the app on purpose, so a typo can never silently weaken security.
    security_mode: Literal["off", "flag", "block"] = "flag"
    security_max_total_chars: int = Field(default=32_000, ge=100)
    # Chat requests per user inside the window. 0 = no rate limit.
    security_chat_rate_max: int = Field(default=120, ge=0)
    security_chat_rate_window_seconds: float = Field(default=60.0, gt=0)
    # Sensitive tool calls (block mode): seconds the user has to approve, and how many
    # approvals one user may have waiting at the same time
    security_approval_timeout_seconds: float = Field(default=60.0, gt=0)
    security_approval_max_pending: int = Field(default=5, ge=1)
    # Failed logins allowed per client address + email inside the window. 0 = no limit.
    security_login_max_attempts: int = Field(default=10, ge=0)
    security_login_window_seconds: float = Field(default=300.0, gt=0)

    # Plugin Marketplace (Phase 29). plugins_dir is relative to omnigen\backend.
    # Comma-separated host names that UTCP plugins may call.
    plugins_dir: str = "plugins"
    plugin_allowed_hosts: str = "127.0.0.1,localhost"

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Create Settings once and reuse it everywhere."""
    return Settings()