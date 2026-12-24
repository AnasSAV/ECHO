from pathlib import Path

import librosa
import soundfile as sf

from app.core.settings import settings


def length_refusal(seconds: float) -> str | None:
    """Why a recording of this length isn't taken, if it isn't."""
    most = settings.MAX_CLIP_SECONDS
    if not 0 < most < seconds:
        return None
    return f"Recordings can be at most {f'{most // 60} minutes' if most >= 120 else f'{most} seconds'} long on this server."


def audio_info(path: Path) -> tuple[float, int]:
    """(duration in seconds, native sample rate), without decoding if possible; (0, 0) if unreadable."""
    try:
        info = sf.info(str(path))
        return float(info.duration), int(info.samplerate)
    except Exception:
        pass
    try:
        # Formats libsndfile can't read (e.g. m4a): decode once
        return float(librosa.get_duration(path=str(path))), int(librosa.get_samplerate(str(path)))
    except Exception:
        return 0.0, 0
