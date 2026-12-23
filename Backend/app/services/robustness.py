"""How a prediction holds up as the audio gets noisier, higher, lower, faster or slower."""
import zlib
from typing import Optional

import torch

from app.services.ground_truth import GroundTruth
from app.services.languages import language_of
from app.services.metrics import transcript_metrics
from app.services.model_loader_service import predict_emotion_audio, transcribe_audio
from app.services.model_registry import emotion_name, is_transcription
from app.services.pertubation_service import add_noise_at_snr, apply_pitch_shift, apply_time_stretch
from app.services.whisper_analysis import SAMPLE_RATE, load_audio_16k

# None is the clip as it is. Noise: dB between clip and noise; pitch: semitones; speed: times as fast.
LEVELS = {
    "noise": [None, 30, 20, 15, 10, 5, 0, -5],
    "pitch": [-6, -4, -2, None, 2, 4, 6],
    "speed": [0.5, 0.75, None, 1.25, 1.5, 2.0],
}


def _changed(audio: torch.Tensor, kind: str, level: Optional[float], seed: int) -> torch.Tensor:
    if level is None:
        return audio
    if kind == "noise":
        # The same noise at every level and on every run, so only its loudness differs along the curve
        return add_noise_at_snr(audio, level, torch.Generator().manual_seed(seed))
    if kind == "pitch":
        return apply_pitch_shift(audio, SAMPLE_RATE, level)
    return apply_time_stretch(audio, 1 / level, SAMPLE_RATE)


def robustness(path: str, model: str, kind: str, truth: GroundTruth) -> dict:
    """
    Predictions for one clip at every level of a change. They are compared with the dataset's
    reference, or, without one, with the prediction for the unchanged clip.
    """
    if kind not in LEVELS:
        raise ValueError(f"Unknown change: {kind}. Use one of: {', '.join(LEVELS)}")
    audio = torch.from_numpy(load_audio_16k(path))[None]
    levels = LEVELS[kind]
    seed = zlib.crc32(audio.numpy().tobytes())
    clips = [_changed(audio, kind, level, seed)[0].numpy() for level in levels]
    clean = levels.index(None)

    if is_transcription(model):
        language = language_of(path)
        texts = [text.strip() for text in transcribe_audio(model, clips, language)]
        reference = truth.transcript or texts[clean]
        points = []
        for text in texts:
            metrics = transcript_metrics(text, reference, language)
            errors = None if metrics["word_error_rate"] is None else sum(
                metrics[k] for k in ("wrong_words", "missing_words", "extra_words"))
            points.append({"prediction": text, "errors": errors, "words": metrics["word_count_truth"],
                           "word_error_rate": metrics["word_error_rate"]})
        known = bool(truth.transcript)
    else:
        results = [predict_emotion_audio(clip, model=model) for clip in clips]
        label = emotion_name(truth.emotion)
        known = label in results[clean]["probabilities"]
        reference = label if known else results[clean]["predicted_emotion"]
        points = [{"prediction": r["predicted_emotion"], "correct": r["predicted_emotion"] == reference,
                   "probability": r["probabilities"][reference]} for r in results]
    return {
        "model": model,
        "kind": kind,
        "reference": reference,
        "reference_is_label": known,
        "points": [{"level": level, **point} for level, point in zip(levels, points)],
    }
