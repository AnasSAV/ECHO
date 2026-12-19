import logging

from .settings import settings


def configure_logging() -> None:
    """Send the app's log records (`app.*` loggers) to stderr alongside uvicorn's."""
    level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    app_logger = logging.getLogger("app")
    app_logger.setLevel(level)
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        app_logger.addHandler(handler)
    # Records stop here instead of also going to the root logger (no duplicates)
    app_logger.propagate = False
