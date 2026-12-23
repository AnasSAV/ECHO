"""
Saliency: which parts of a clip a model's output depends on.

What is explained:
  Whisper   log-probability of the transcript it produced, or of one of its words
  Wav2Vec2  score of the emotion it predicted

Methods:
  gradient  size of the gradient in Whisper's encoder: how sensitive the output is to each moment
  gradcam   Grad-CAM on the middle encoder layer of the emotion model
  ig        Integrated Gradients, from silence to the clip
  shap      GradientShap: like `ig`, averaged over random noisy points on that path
  lime      LIME: silence random stretches of audio and fit a linear model to the effect
All but `gradient` are signed: positive parts support the output, negative ones work against it.

Each model offers the methods that pass a deletion test on it (silencing the quarter of the clip
ranked highest must hurt more than silencing a random quarter). Grad-CAM fails it on Whisper,
whose output isn't a pooled classification, so Whisper has `gradient` instead.

A method that fails raises; nothing is substituted for its result.
"""
import logging
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
from captum.attr import IntegratedGradients

from app.core.settings import settings
from app.services.model_loader_service import _whisper_id, get_emotion, get_whisper
from app.services.whisper_analysis import NoSpeechError, _analyse, load_audio_16k, word_chunks

logger = logging.getLogger(__name__)

# The first one is the default
WHISPER_METHODS = ("gradient", "ig", "shap", "lime")
EMOTION_METHODS = ("gradcam", "ig", "shap", "lime")
SAMPLE_RATE = 16000
EMOTION_SEGMENTS = 32
SERIES_FPS = 50
IG_STEPS = 32
IG_STEPS_LOW_MEMORY = 8
SHAP_SAMPLES = 24
SHAP_NOISE = 0.09
SEED = 0


@dataclass
class Explained:
    """A model output as a function of its input, and how that input lines up with time."""
    inputs: torch.Tensor                             # [1, ..., time]
    baseline: torch.Tensor                           # the same clip, silent
    score: Callable[[torch.Tensor], torch.Tensor]    # batch of inputs -> [batch]
    layer: torch.nn.Module                           # where `gradient` and `gradcam` look
    fps: float                                       # input steps per second
    layer_fps: float
    duration: float                                  # seconds of real audio in `inputs`
    segments: list                                   # (start, end, word or None)
    batch: int = 8


# --- Methods: each returns contributions over time and their rate in values per second ---

def _hidden_and_gradient(x: Explained):
    """Output of `x.layer` for the clip and the gradient of the score there: [frames, channels] each."""
    kept = {}

    def keep(_module, _inputs, output):
        hidden = output if torch.is_tensor(output) else output[0]
        hidden.retain_grad()
        kept["hidden"] = hidden

    handle = x.layer.register_forward_hook(keep)
    try:
        with torch.enable_grad():
            x.score(x.inputs.detach().requires_grad_(True)).sum().backward(inputs=[kept["hidden"]])
    finally:
        handle.remove()
    n = max(1, int(np.ceil(x.duration * x.layer_fps)))
    return kept["hidden"].detach()[0, :n].float(), kept["hidden"].grad[0, :n].float()


def _gradient(x: Explained):
    _, gradient = _hidden_and_gradient(x)
    return gradient.norm(dim=1).cpu().numpy(), x.layer_fps


def _gradcam(x: Explained):
    hidden, gradient = _hidden_and_gradient(x)
    # Channel weights are the gradients averaged over time, as in the Grad-CAM paper
    return (hidden @ gradient.mean(dim=0)).cpu().numpy(), x.layer_fps


def _over_time(attributions: torch.Tensor) -> np.ndarray:
    values = attributions.detach().float()[0]
    return (values.sum(dim=0) if values.ndim == 2 else values).cpu().numpy()


def _integrated_gradients(x: Explained):
    ig = IntegratedGradients(x.score)
    try:
        attributions = ig.attribute(x.inputs, baselines=x.baseline, n_steps=IG_STEPS, internal_batch_size=x.batch)
    except torch.cuda.OutOfMemoryError:
        # Fewer steps on the same device: the model is shared and never moved
        logger.warning("Out of GPU memory during Integrated Gradients; retrying with fewer steps")
        torch.cuda.empty_cache()
        attributions = ig.attribute(x.inputs, baselines=x.baseline, n_steps=IG_STEPS_LOW_MEMORY, internal_batch_size=1)
    return _over_time(attributions), x.fps


def _gradient_shap(x: Explained):
    # Own generator: the same clip always gets the same explanation
    generator = torch.Generator(device=x.inputs.device).manual_seed(SEED)
    total = torch.zeros_like(x.inputs, dtype=torch.float32)
    for _ in range(SHAP_SAMPLES):
        noise = torch.randn(x.inputs.shape, generator=generator, device=x.inputs.device, dtype=x.inputs.dtype)
        noisy = x.inputs + SHAP_NOISE * noise
        position = torch.rand(1, generator=generator, device=x.inputs.device, dtype=x.inputs.dtype)
        point = (x.baseline + position * (noisy - x.baseline)).detach().requires_grad_(True)
        gradient, = torch.autograd.grad(x.score(point).sum(), point)
        total += (gradient * (noisy - x.baseline)).detach().float()
    return _over_time(total / SHAP_SAMPLES), x.fps


def _stretches(x: Explained) -> list:
    """The clip cut at every segment boundary, so stretches without a word are included."""
    cuts = sorted({0.0, x.duration, *(min(t, x.duration) for s in x.segments for t in s[:2])})
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a > 1e-3]


def _lime(x: Explained):
    stretches = _stretches(x)
    n = len(stretches)
    rng = np.random.default_rng(SEED)
    keep = rng.random((min(256, max(64, 6 * n)), n)) < 0.5
    keep[0] = True  # the clip itself
    bounds = [(int(round(a * x.fps)), int(round(b * x.fps))) for a, b in stretches]
    scores = []
    with torch.no_grad():
        for i in range(0, len(keep), x.batch):
            rows = keep[i:i + x.batch]
            batch = x.inputs.repeat(len(rows), *[1] * (x.inputs.ndim - 1))
            for r, row in enumerate(rows):
                for (a, b), kept in zip(bounds, row):
                    if not kept:
                        batch[r, ..., a:b] = x.baseline[0, ..., a:b]
            scores.append(x.score(batch).float().cpu().numpy())
    scores = np.concatenate(scores)

    # Weighted ridge regression; samples closer to the original clip count more
    distance = 1 - np.sqrt(keep.mean(axis=1))
    weight = np.sqrt(np.exp(-(distance ** 2) / 0.25 ** 2))[:, None]
    design = np.hstack([np.ones((len(keep), 1)), keep]) * weight
    penalty = np.eye(n + 1)
    penalty[0, 0] = 0
    effect = np.linalg.solve(design.T @ design + penalty, design.T @ (scores[:, None] * weight))[1:, 0]

    timeline = np.zeros(max(1, int(np.ceil(x.duration * SERIES_FPS))))
    for (a, b), value in zip(stretches, effect):
        i, j = _span(a, b, SERIES_FPS, len(timeline))
        timeline[i:j] = value / (j - i)
    return timeline, SERIES_FPS


_METHODS = {"gradient": _gradient, "gradcam": _gradcam, "ig": _integrated_gradients, "shap": _gradient_shap, "lime": _lime}


# --- Models ---

def _whisper_explained(bundle, analysis, word_index: Optional[int]) -> Explained:
    words = analysis.words
    if word_index is not None and not 0 <= word_index < len(words):
        raise ValueError(f"word_index must be between 0 and {len(words) - 1}")
    ids = analysis.decoder_ids
    first, last = analysis.prefix_length, ids.shape[1] - 1
    if word_index is not None:
        first, last = words[word_index].first, words[word_index].last
    targets = ids[:, first:last]

    def score(features):
        # Position p of the decoder predicts token p + 1
        logits = bundle.model(features, decoder_input_ids=ids[:, :-1].expand(len(features), -1),
                              use_cache=False).logits[:, first - 1:last - 1]
        log_probs = logits.float().log_softmax(dim=-1)
        return log_probs.gather(-1, targets.expand(len(features), -1)[..., None])[..., 0].mean(dim=-1)

    features = analysis.features
    return Explained(
        inputs=features,
        baseline=torch.full_like(features, float(features.min())),  # Whisper's value for silence
        score=score,
        layer=bundle.model.model.encoder.layers[3 * bundle.model.config.encoder_layers // 4],
        fps=100,
        layer_fps=50,
        duration=analysis.analysed_duration,
        segments=[(w.start, w.end, w.text) for w in words],
    )


def _emotion_explained(emo, audio: np.ndarray):
    values, mask = emo.inputs(audio, SAMPLE_RATE)
    with torch.no_grad():
        label = int(emo.model(input_values=values, attention_mask=mask).logits[0].argmax())
    duration = len(audio) / SAMPLE_RATE
    edges = np.linspace(0, duration, EMOTION_SEGMENTS + 1)

    def score(batch):
        batch_mask = mask.expand(len(batch), -1) if mask is not None else None
        return emo.model(input_values=batch, attention_mask=batch_mask).logits[:, label]

    return Explained(
        inputs=values,
        baseline=torch.zeros_like(values),
        score=score,
        layer=emo.model.wav2vec2.encoder.layers[emo.model.config.num_hidden_layers // 2],
        fps=SAMPLE_RATE,
        layer_fps=50,
        duration=duration,
        segments=[(float(a), float(b), None) for a, b in zip(edges, edges[1:])],
        batch=4,
    ), emo.model.config.id2label[label]


# --- Result ---

def _span(start: float, end: float, fps: float, length: int) -> tuple:
    i = min(length - 1, max(0, int(round(start * fps))))
    return i, min(length, max(i + 1, int(round(end * fps))))


def _result(x: Explained, values: np.ndarray, fps: float) -> dict:
    if not np.isfinite(values).all():
        raise RuntimeError("The model returned invalid gradients for this clip")
    values = values[: max(1, int(np.ceil(x.duration * fps)))]
    totals = []
    for start, end, _ in x.segments:
        i, j = _span(start, end, fps, len(values))
        totals.append(float(values[i:j].sum()))
    strongest = max([t for t in totals if t > 0], default=0)
    segments = []
    for (start, end, word), total in zip(x.segments, totals):
        segment = {"start_time": start, "end_time": end, "saliency": total,
                   "intensity": max(0.0, total) / strongest if strongest else 0.0}
        if word:
            segment["word"] = word
        segments.append(segment)

    # The same contributions on a regular grid, lightly smoothed, positive part only
    n = max(1, int(np.ceil(x.duration * SERIES_FPS)))
    grid = np.array([values[slice(*_span(i / SERIES_FPS, (i + 1) / SERIES_FPS, fps, len(values)))].sum()
                     for i in range(n)])
    if n >= 5:
        grid = np.convolve(grid, np.ones(5) / 5, mode="same")
    grid = np.clip(grid, 0, None)
    series = grid / grid.max() if grid.max() > 0 else grid
    return {"segments": segments, "series": series.tolist(), "analysed_duration": x.duration}


def _run(x: Explained, method: str) -> dict:
    return _result(x, *_METHODS[method](x))


def methods_for(model: str) -> tuple:
    return EMOTION_METHODS if model == "wav2vec2" else WHISPER_METHODS


def generate_saliency(audio_file_path: str, model: str, method: Optional[str] = None,
                      word_index: Optional[int] = None) -> dict:
    """Explain `model`'s output for a clip. `word_index` picks one word of Whisper's transcript."""
    methods = methods_for(model)
    method = method or methods[0]
    if method not in methods:
        raise ValueError(f"{model} has no method {method}. Use one of: {', '.join(methods)}")
    audio = load_audio_16k(audio_file_path)
    result = {"model": model, "method": method, "total_duration": len(audio) / SAMPLE_RATE}

    if model.startswith("whisper-"):
        bundle = get_whisper(_whisper_id(model.split("-", 1)[1]))
        # The models are shared by all requests; an explanation is many passes through one
        with bundle.lock:
            with torch.no_grad():
                analysis = _analyse(bundle, audio, keep_attention=False)
            if not analysis.words:
                raise NoSpeechError("Whisper found no speech in this clip, so there is no transcript to explain")
            result.update(_run(_whisper_explained(bundle, analysis, word_index), method))
        word = analysis.words[word_index].text if word_index is not None else None
        return {**result, "target": f'the word "{word}"' if word else "the transcript",
                "words": word_chunks(analysis), "word_index": word_index}

    if model != "wav2vec2":
        raise ValueError(f"Unsupported model: {model}")
    emo = get_emotion()
    with emo.lock:
        # Attention memory grows with the square of the length, so long clips are cut
        x, emotion = _emotion_explained(emo, audio[: settings.MAX_SALIENCY_SECONDS * SAMPLE_RATE])
        result.update(_run(x, method))
    return {**result, "emotion": emotion, "target": f'the emotion "{emotion}"'}
