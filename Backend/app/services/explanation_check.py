"""
Does an explanation hold? Silence what it calls important and see what happens to the output.

The clip is cut into equal slices, which are silenced from the most to the least important.
If the explanation is right, the output suffers sooner than when slices are silenced in a
random order. Both are compared over the whole curve, by how much probability is lost on average.
"""
from typing import Optional

import numpy as np
import torch

from app.core.settings import settings
from app.services.model_loader_service import get_emotion, temperature_of, whisper_for
from app.services.model_registry import is_transcription
from app.services import saliency_service as sal
from app.services.whisper_analysis import NoSpeechError, _start_tokens, generate, load_audio_16k, recent_analysis

SLICES = 32
REMOVED = (0, 2, 4, 6, 8, 12, 16)   # slices silenced at each point of the curve
SHOWN_AT = 8                         # a quarter of the clip: the prediction is made again without it
RANDOM_ORDERS = 10
# How much more than random removal the important parts must matter
CLEAR = 1.5
# Average losses below this are too small to tell a good explanation from a bad one
NOTICEABLE = 0.02
SEED = 0


def _slice_importance(x: "sal.Explained", method: str) -> np.ndarray:
    """What the method gives each equal slice of the clip, from the same values as shown on screen."""
    values, fps = sal._METHODS[method](x)
    if not np.isfinite(values).all():
        raise RuntimeError("The model returned invalid gradients for this clip")
    edges = np.linspace(0, x.duration, SLICES + 1)
    return np.array([values[slice(*sal._span(a, b, fps, len(values)))].sum() for a, b in zip(edges, edges[1:])])


def _silenced(x: "sal.Explained", slices) -> torch.Tensor:
    changed = x.inputs.clone()
    edges = np.round(np.linspace(0, x.duration, SLICES + 1) * x.fps).astype(int)
    for i in slices:
        changed[..., edges[i]:edges[i + 1]] = x.baseline[..., edges[i]:edges[i + 1]]
    return changed


def _scores(x: "sal.Explained", removals: list, score=None) -> np.ndarray:
    """The model's score with each of the given sets of slices silenced."""
    score = score or x.score
    out = []
    with torch.no_grad():
        for i in range(0, len(removals), x.batch):
            batch = torch.cat([_silenced(x, slices) for slices in removals[i:i + x.batch]])
            out.append(score(batch).float().cpu().numpy())
    return np.concatenate(out)


def _verdict(important_drop: float, random_drop: float) -> str:
    if max(important_drop, random_drop) < NOTICEABLE:
        return "unclear"
    if important_drop <= random_drop:
        return "fails"
    return "holds" if important_drop >= CLEAR * random_drop else "weak"


def _check(x: "sal.Explained", method: str, probability) -> dict:
    """`probability` gives the probability of the explained output for each of several removals."""
    order = np.argsort(-_slice_importance(x, method), kind="stable")
    rng = np.random.default_rng(SEED)
    orders = [order] + [rng.permutation(SLICES) for _ in range(RANDOM_ORDERS)]
    values = probability([o[:k].tolist() for o in orders for k in REMOVED]).reshape(len(orders), len(REMOVED))
    important, random = values[0], values[1:].mean(axis=0)
    important_drop, random_drop = (float((v[0] - v[1:]).mean()) for v in (important, random))
    return {
        "removed": [k / SLICES for k in REMOVED],
        "important": important.tolist(),
        "random": random.tolist(),
        "random_low": values[1:].min(axis=0).tolist(),
        "random_high": values[1:].max(axis=0).tolist(),
        "shown_at": SHOWN_AT / SLICES,
        "important_drop": important_drop,
        "random_drop": random_drop,
        "verdict": _verdict(important_drop, random_drop),
        "top_slices": sorted(order[:SHOWN_AT].tolist()),
        "slice_seconds": x.duration / SLICES,
    }


def check_explanation(audio_file_path: str, model: str, method: Optional[str] = None,
                      word_index: Optional[int] = None) -> dict:
    """Test the explanation that generate_saliency gives for the same arguments."""
    methods = sal.methods_for(model)
    method = method or methods[0]
    if method not in methods:
        raise ValueError(f"{model} has no method {method}. Use one of: {', '.join(methods)}")
    result = {"model": model, "method": method, "word_index": word_index}

    if is_transcription(model):
        bundle, analysis = whisper_for(model), recent_analysis(audio_file_path, model)
        if not analysis.words:
            raise NoSpeechError("Whisper found no speech in this clip, so there is no transcript to explain")
        with bundle.lock:
            x = sal._whisper_explained(bundle, analysis, word_index)
            # The score is the mean log-probability of the tokens; its exponential is their (geometric) mean
            result.update(_check(x, method, lambda removals: np.exp(_scores(x, removals))))
            with torch.no_grad():
                tok = bundle.processor.tokenizer
                ids = generate(bundle, _silenced(x, result["top_slices"]), _start_tokens(bundle, x.inputs)[1])
        end = tok.convert_tokens_to_ids("<|endoftext|>")
        target = f'the word "{analysis.words[word_index].text}"' if word_index is not None else "the transcript"
        return {**result, "target": target, "before": analysis.text,
                "after": tok.decode([t for t in ids if t < end]).strip()}

    emo = get_emotion(model)
    audio = load_audio_16k(audio_file_path)[: settings.MAX_SALIENCY_SECONDS * sal.SAMPLE_RATE]
    with emo.lock:
        x, emotion = sal._emotion_explained(emo, audio)
        label = emo.labels.index(emotion)
        _, mask = emo.inputs(audio, sal.SAMPLE_RATE)

        def probabilities(batch):
            batch_mask = mask.expand(len(batch), -1) if mask is not None else None
            logits = emo.model(input_values=batch, attention_mask=batch_mask).logits.float()
            return (logits / temperature_of(model)).softmax(dim=-1)

        result.update(_check(x, method, lambda removals: _scores(x, removals, lambda b: probabilities(b)[:, label])))
        with torch.no_grad():
            after = int(probabilities(_silenced(x, result["top_slices"]))[0].argmax())
    return {**result, "target": f'the emotion "{emotion}"', "before": emotion, "after": emo.labels[after]}
