from typing import Optional

from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    REDIS_URL: str = "redis://localhost:6379/0"
    SESSION_COOKIE_NAME: str = "sid"
    SESSION_TTL_SECONDS: int = 24 * 60 * 60
    COOKIE_SECURE: bool = False
    COOKIE_SAMESITE: str = "lax"  # use "none" on cross-site + https
    COOKIE_DOMAIN: str | None = None

    # Results, custom datasets and unfinished jobs. Never inside UPLOAD_DIR, whose files are served
    DATABASE_PATH: str = "storage/echo.db"
    MAX_RESULTS_MB: int = 2048        # the least recently used results go first

    # Uploads (relative to the backend's working directory)
    UPLOAD_DIR: str = "uploads"
    MAX_UPLOAD_MB: int = 100          # per audio file
    MAX_REQUEST_MB: int = 500         # whole request body (multi-file dataset uploads)

    # Whisper decoding language (ISO code). The bundled datasets are English; empty = detect per clip.
    WHISPER_LANGUAGE: str = "en"
    # More models from Hugging Face for the model menu, comma-separated, as task:owner/name. Tasks:
    # transcription (any Whisper model) and emotion (a Wav2Vec2-like audio classifier). Example:
    # transcription:openai/whisper-small,emotion:superb/wav2vec2-base-superb-er
    EXTRA_MODELS: str = ""
    # Models to load at startup instead of on first request, comma-separated:
    # wavlm, wav2vec2, whisper-base, whisper-large, ... Empty = load on first use.
    PRELOAD_MODELS: str = ""

    # Models that users add for themselves from Hugging Face. They are never stored, only kept in memory.
    OWN_MODELS_AT_ONCE: int = 2              # in memory at the same time, one per user; 0 = not offered
    OWN_MODEL_MAX_MB: int = 4096             # size of the weights
    OWN_MODEL_IDLE_SECONDS: int = 60 * 60    # without use before a model leaves the memory

    # The assistant that answers questions about results. Address of a server that speaks the
    # protocol of OpenAI's chat completions with tools and pictures, such as llama.cpp's; empty = not
    # offered. Questions and attached files are sent there and nowhere else: see deploy/assistant.sh
    ASSISTANT_URL: str = ""
    ASSISTANT_NAME: str = "Qwen3.5 9B"       # shown to people
    ASSISTANT_THINKS: bool = False           # lets the model think before it answers, which takes longer
    ASSISTANT_SECONDS: int = 240             # longest time for one answer
    ASSISTANT_WAITING: int = 8               # questions at once, of everyone together; more are refused
    GUIDE_DIR: str = ""                      # the documentation it reads; the docs folder unless given

    # Longest stretch of audio the emotion model is explained on (memory grows with its square)
    MAX_SALIENCY_SECONDS: int = 12
    # Divides the scores of the built-in emotion models before they become probabilities, in place of
    # each model's own value (model_registry.py), which makes confidence match how often it is right
    # on new speech. 1 = scores as they are.
    EMOTION_TEMPERATURE: Optional[float] = None

    # Level for the app's own loggers (DEBUG, INFO, WARNING, ...)
    LOG_LEVEL: str = "INFO"

    # How often to delete uploads no live session owns (seconds); 0 disables
    UPLOAD_SWEEP_INTERVAL_SECONDS: int = 60 * 60

    # --- For a server that is open to everyone, see docs/DEPLOYMENT.md. 0 = no limit
    # The header in which the proxy says who a request comes from, such as CF-Connecting-IP. Only set
    # it if the server can't be reached except through that proxy: anyone else could make it up
    VISITOR_ADDRESS_HEADER: str = ""
    VISITOR_REQUESTS_PER_MINUTE: int = 0
    VISITOR_WORK_AT_ONCE: int = 0            # requests that make a model work; more of them wait
    VISITOR_UPLOAD_MB_PER_DAY: int = 0
    VISITOR_JOBS_AT_ONCE: int = 0            # running or paused
    VISITOR_JOB_FILES_PER_DAY: int = 0
    VISITOR_OWN_MODELS_PER_DAY: int = 0
    VISITOR_QUESTIONS_PER_DAY: int = 0       # to the assistant
    MAX_UPLOADS_GB: float = 0                # of all visitors together
    # Length of an uploaded recording. The memory that the emotion models need grows with its square:
    # 1 minute takes 5 GB, 2 minutes 14 GB and 5 minutes 75 GB
    MAX_CLIP_SECONDS: int = 0
    MAX_GPU_MEMORY_GB: float = 0             # what doesn't fit fails, instead of taking the computer down

    # Exposes request headers and cookies; never enable outside local debugging.
    ENABLE_DEBUG_ROUTES: bool = False

settings = Settings()
