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
    # wav2vec2, whisper-base, whisper-large, ... Empty = load on first use.
    PRELOAD_MODELS: str = ""

    # Longest stretch of audio the emotion model is explained on (memory grows with its square)
    MAX_SALIENCY_SECONDS: int = 12
    # Divides the emotion scores before they become probabilities. The model is far too sure of
    # itself: on CREMA-D, which it was not trained on, it was right 47% of the time at 94%
    # confidence. 4.75, fitted on half of its speakers, brings the other half to 51%. 1 = off.
    EMOTION_TEMPERATURE: float = 4.75

    # Level for the app's own loggers (DEBUG, INFO, WARNING, ...)
    LOG_LEVEL: str = "INFO"

    # How often to delete uploads no live session owns (seconds); 0 disables
    UPLOAD_SWEEP_INTERVAL_SECONDS: int = 60 * 60

    # Exposes request headers and cookies; never enable outside local debugging.
    ENABLE_DEBUG_ROUTES: bool = False

settings = Settings()
