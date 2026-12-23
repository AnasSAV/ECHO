from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    REDIS_URL: str = "redis://localhost:6379/0"
    SESSION_COOKIE_NAME: str = "sid"
    SESSION_TTL_SECONDS: int = 24 * 60 * 60
    COOKIE_SECURE: bool = False
    COOKIE_SAMESITE: str = "lax"  # use "none" on cross-site + https
    COOKIE_DOMAIN: str | None = None

    # Uploads (relative to the backend's working directory)
    UPLOAD_DIR: str = "uploads"
    MAX_UPLOAD_MB: int = 100          # per audio file
    MAX_REQUEST_MB: int = 500         # whole request body (multi-file dataset uploads)

    # Whisper decoding language (ISO code). The bundled datasets are English; empty = detect per clip.
    WHISPER_LANGUAGE: str = "en"
    # Models to load at startup instead of on first request, comma-separated:
    # wav2vec2, whisper-base, whisper-large. Empty = load on first use.
    PRELOAD_MODELS: str = ""

    # Level for the app's own loggers (DEBUG, INFO, WARNING, ...)
    LOG_LEVEL: str = "INFO"

    # How often to delete uploads no live session owns (seconds); 0 disables
    UPLOAD_SWEEP_INTERVAL_SECONDS: int = 60 * 60

    # Exposes request headers and cookies; never enable outside local debugging.
    ENABLE_DEBUG_ROUTES: bool = False

settings = Settings()
