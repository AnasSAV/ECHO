from pathlib import Path

import librosa
import soundfile as sf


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
