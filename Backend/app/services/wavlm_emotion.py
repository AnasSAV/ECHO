"""
The application's own emotion model: Microsoft's WavLM Large with a classifier trained by
scripts/train_emotion_model.py. The classifier is kept here, in a file of about 1 MB; WavLM is
downloaded from Hugging Face like any other model.
"""
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, WavLMForSequenceClassification, WavLMModel

BASE = "microsoft/wavlm-large"
REVISION = "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"   # the classifier was trained on these weights
WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "wavlm_emotion.safetensors"
LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")


def load_encoder(config=None) -> WavLMModel:
    return WavLMModel.from_pretrained(BASE, revision=REVISION, config=config, dtype=torch.float32).eval()


def load_wavlm_emotion() -> WavLMForSequenceClassification:
    config = AutoConfig.from_pretrained(
        BASE, revision=REVISION, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)}, use_weighted_layer_sum=True, classifier_proj_size=256)
    with torch.device("meta"):
        model = WavLMForSequenceClassification(config)
    model.wavlm = load_encoder(config)
    problems = model.load_state_dict(load_file(WEIGHTS), strict=False, assign=True)
    missing = [name for name in problems.missing_keys if not name.startswith("wavlm.")]
    if missing or problems.unexpected_keys:
        raise ValueError(f"{WEIGHTS} doesn't fit the model: {missing + problems.unexpected_keys}")
    return model.eval()
