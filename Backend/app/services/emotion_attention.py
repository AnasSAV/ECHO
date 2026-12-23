"""Self-attention of an emotion model: which moments of the clip each moment looks at."""
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from app.core.cache_keys import file_fingerprint
from app.core.settings import settings
from app.services.model_loader_service import get_emotion
from app.services.whisper_analysis import SAMPLE_RATE, load_audio_16k

BINS = 48           # moments per clip in the result
_RECENT_CLIPS = 16
_recent: "OrderedDict[tuple, dict]" = OrderedDict()
_recent_lock = threading.Lock()


def _bin_edges(frames: int) -> np.ndarray:
    return np.unique(np.round(np.linspace(0, frames, min(BINS, frames) + 1)).astype(int))


def _attention(audio_file, model: str) -> dict:
    audio = load_audio_16k(audio_file)
    # The weights of a clip grow with the square of its length
    analysed = audio[: settings.MAX_SALIENCY_SECONDS * SAMPLE_RATE]
    emo = get_emotion(model)
    values, mask = emo.inputs(analysed, SAMPLE_RATE)
    with emo.lock, torch.no_grad():
        attentions = emo.model(input_values=values, attention_mask=mask, output_attentions=True).attentions
    if not attentions or attentions[0] is None:
        raise RuntimeError("The model returned no attention weights")
    frames = attentions[0].shape[-1]
    edges = _bin_edges(frames)
    pool = torch.zeros(len(edges) - 1, frames, device=attentions[0].device)
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        pool[i, a:b] = 1
    mean = pool / pool.sum(dim=1, keepdim=True)
    # Rows: average over the attending moment's frames; columns: total over the attended moment's
    weights = torch.stack([mean @ layer[0].float() @ pool.T for layer in attentions])
    return {"weights": weights.cpu().numpy(), "edges": edges / frames * len(analysed) / SAMPLE_RATE,
            "duration": len(audio) / SAMPLE_RATE, "analysed": len(analysed) / SAMPLE_RATE}


def emotion_attention(audio_file, model: str, layer, head: int) -> dict:
    """One head's attention (rows add up to 1), and how much of it every moment receives."""
    config = get_emotion(model).model.config
    layers, heads = config.num_hidden_layers, config.num_attention_heads
    layer = layers // 2 if layer is None else layer
    if not 0 <= layer < layers or not 0 <= head < heads:
        raise ValueError(f"{model} has layers 0-{layers - 1} and heads 0-{heads - 1}")

    key = (model, file_fingerprint(Path(audio_file)))
    with _recent_lock:
        kept = _recent.get(key)
    if kept is None:
        kept = _attention(audio_file, model)
        with _recent_lock:
            _recent[key] = kept
            while len(_recent) > _RECENT_CLIPS:
                _recent.popitem(last=False)
    weights = kept["weights"][layer, head]
    return {
        "model": model, "layer": layer, "head": head, "layers": layers, "heads": heads,
        "times": kept["edges"].tolist(),
        "matrix": np.round(weights, 5).tolist(),
        "received": weights.mean(axis=0).tolist(),
        "total_duration": kept["duration"], "analysed_duration": kept["analysed"],
    }
