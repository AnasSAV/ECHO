#!/usr/bin/env python3
"""
Train the classifier of the built-in WavLM emotion model (app/services/wavlm_emotion.py).

    python scripts/get_datasets.py all
    python scripts/train_emotion_model.py            # about 10 minutes on a GPU
    python scripts/train_emotion_model.py --check    # only measure the model that is there

WavLM itself stays as Microsoft trained it. What is trained is a weight for each of its layers and
two small matrices, on the average of the layers over time. Fine-tuning WavLM's attention as well
was tried (low-rank updates) and was worse on datasets it had not seen: 62% instead of 67%.

Only datasets whose licences allow any use are trained on. TEST is never trained on: neither for
choosing settings, which was done by leaving out one training dataset at a time, nor for the
temperature, which is fitted on the predictions for those left out.
"""
import argparse
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile
import torch
from safetensors.torch import save_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services import dataset_service, wavlm_emotion  # noqa: E402
from app.services.model_registry import emotion_name  # noqa: E402

TRAIN = ("crema-d-full", "enterface", "jl-corpus", "emns", "oreau", "emozionalmente", "mesd", "resd", "subesco")
TEST = ("ravdess-full", "tess", "emodb", "cafe", "pavoque", "nemo")
LABELS = list(wavlm_emotion.LABELS)
RATE = 16000
MAX_SECONDS = 15
BATCH_SECONDS = 60
EPOCHS, BATCH, LEARNING_RATE, WEIGHT_DECAY, DROPOUT = 12, 512, 1e-3, 0.1, 0.5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --- Clips ---

def clips_of(dataset: str):
    """Files and labels of the clips whose emotion is one of the model's."""
    rows = [(row["filename"], emotion_name(row["emotion"])) for row in dataset_service.load_metadata(dataset)]
    rows = [(name, label) for name, label in rows if label in LABELS]
    return [dataset_service.resolve_file(dataset, name) for name, _ in rows], np.array([LABELS.index(e) for _, e in rows])


def read(path) -> np.ndarray:
    audio, rate = soundfile.read(path, dtype="float32")
    audio = audio.mean(axis=1) if audio.ndim > 1 else audio
    audio = audio if rate == RATE else librosa.resample(audio, orig_sr=rate, target_sr=RATE)
    audio = audio[: MAX_SECONDS * RATE]
    return (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)   # as WavLM's feature extractor does


@torch.no_grad()
def layer_averages(wavlm, paths) -> torch.Tensor:
    """(clips, layers, size): each layer's output averaged over the clip"""
    result = None
    order = np.argsort([soundfile.info(path).duration for path in paths])
    start = 0
    while start < len(order):
        batch = [read(paths[i]) for i in order[start:start + 32]]
        fits = max(1, int(BATCH_SECONDS * RATE // max(map(len, batch))))
        batch = batch[:fits]
        chosen, start = order[start:start + len(batch)], start + len(batch)
        length = max(map(len, batch))
        values = torch.tensor(np.stack([np.pad(a, (0, length - len(a))) for a in batch])).to(DEVICE)
        mask = torch.tensor(np.stack([np.arange(length) < len(a) for a in batch])).long().to(DEVICE)
        with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == "cuda"):
            layers = wavlm(values, attention_mask=mask, output_hidden_states=True).hidden_states
        frames = wavlm._get_feature_vector_attention_mask(layers[0].shape[1], mask)[..., None].float()
        pooled = torch.stack([(layer.float() * frames).sum(1) / frames.sum(1) for layer in layers], dim=1)
        if result is None:
            result = torch.zeros((len(paths), *pooled.shape[1:]), dtype=torch.float16)
        result[torch.as_tensor(chosen)] = pooled.half().cpu()
    return result


# --- Classifier ---

class Classifier(nn.Module):
    """Has the form of transformers' WavLMForSequenceClassification, apart from the scaling of its input."""

    def __init__(self, layers: int, size: int, projected: int = 256):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(layers))
        self.scale = nn.BatchNorm1d(size, affine=False, momentum=0.02)
        self.dropout = nn.Dropout(DROPOUT)
        self.projector = nn.Linear(size, projected)
        self.classifier = nn.Linear(projected, len(LABELS))

    def forward(self, x):
        x = (x * self.layer_weights.softmax(0)[None, :, None]).sum(1)
        return self.classifier(self.dropout(self.projector(self.dropout(self.scale(x)))))

    def weights(self) -> dict:
        """With the scaling made part of the projection"""
        deviation = (self.scale.running_var + self.scale.eps).sqrt()
        projection = self.projector.weight / deviation
        return {
            "layer_weights": self.layer_weights,
            "projector.weight": projection, "projector.bias": self.projector.bias - projection @ self.scale.running_mean,
            "classifier.weight": self.classifier.weight, "classifier.bias": self.classifier.bias,
        }


def train(x: torch.Tensor, y: torch.Tensor, seed: int = 0) -> Classifier:
    torch.manual_seed(seed)
    model = Classifier(*x.shape[1:]).to(DEVICE)
    steps = EPOCHS * len(x) // BATCH
    optimizer = torch.optim.AdamW([
        {"params": [model.layer_weights], "weight_decay": 0},
        {"params": [*model.projector.parameters(), *model.classifier.parameters()]}], weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [20 * LEARNING_RATE, LEARNING_RATE], total_steps=steps)
    for _ in range(steps):
        batch = torch.randint(len(x), (BATCH,), device=x.device)
        loss = nn.functional.cross_entropy(model(x[batch].float()), y[batch], label_smoothing=0.1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval()


@torch.no_grad()
def scores(model, x) -> torch.Tensor:
    return torch.cat([model(part.float()) for part in x.split(2048)])


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    """The one under which the right answers are most likely, every dataset counting the same"""
    choices = np.arange(0.5, 5.01, 0.05)
    return round(float(min(choices, key=lambda t: sum(
        nn.functional.cross_entropy(l / float(t), k).item() for l, k in zip(logits, y)))), 2)


# --- Results ---

def balanced_accuracy(predicted: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean([(predicted[y == k] == k).mean() for k in np.unique(y)]))


def report(name: str, logits: torch.Tensor, y: torch.Tensor, temperature: float) -> tuple:
    confidence, predicted = (logits.float() / temperature).softmax(-1).max(-1)
    right = (predicted == y).float().mean().item()
    balanced = balanced_accuracy(predicted.cpu().numpy(), y.cpu().numpy())
    print(f"  {name:16} {len(y):6} clips   right {right:6.1%}   balanced over emotions {balanced:6.1%}   "
          f"confidence {confidence.mean().item():6.1%}", flush=True)
    return right, balanced, confidence.mean().item()


def total(name: str, results: list) -> None:
    right, balanced, confidence = np.mean(results, axis=0)
    print(f"  {name:16} {'':12}   right {right:6.1%}   balanced over emotions {balanced:6.1%}   confidence {confidence:6.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="measure the present model on TEST, without training")
    parser.add_argument("--temperature", type=float, default=1.0, help="for the confidence shown by --check")
    arguments = parser.parse_args()
    missing = [n for n in (TEST if arguments.check else TRAIN + TEST) if not dataset_service.DATASET_PATHS[n].exists()]
    if missing:
        parser.error(f"download these first: python scripts/get_datasets.py {' '.join(missing)}")

    wavlm = wavlm_emotion.load_encoder().to(DEVICE)
    data = {}
    for name in TEST if arguments.check else TRAIN + TEST:
        start = time.time()
        paths, y = clips_of(name)
        data[name] = layer_averages(wavlm, paths).to(DEVICE), torch.tensor(y).to(DEVICE)
        print(f"{name}: {len(paths)} clips, {time.time() - start:.0f} s", flush=True)

    if arguments.check:
        model, temperature = wavlm_emotion.load_wavlm_emotion().to(DEVICE), arguments.temperature
        weights = model.layer_weights.softmax(0)[None, :, None]
        test = {name: model.classifier(model.projector((x.float() * weights).sum(1))).detach() for name, (x, _) in
                ((name, data[name]) for name in TEST)}
    else:
        left_out = {}
        for name in TRAIN:
            others = [data[n] for n in TRAIN if n != name]
            left_out[name] = scores(train(torch.cat([x for x, _ in others]), torch.cat([y for _, y in others])), data[name][0])
        temperature = fit_temperature(left_out.values(), [data[n][1] for n in TRAIN])
        print(f"\nTrained on the other datasets (temperature {temperature}):")
        total("average", [report(n, left_out[n], data[n][1], temperature) for n in TRAIN])

        model = train(torch.cat([data[n][0] for n in TRAIN]), torch.cat([data[n][1] for n in TRAIN]))
        wavlm_emotion.WEIGHTS.parent.mkdir(exist_ok=True)
        save_file({name: value.detach().contiguous().cpu() for name, value in model.weights().items()}, wavlm_emotion.WEIGHTS)
        wavlm_emotion.WEIGHTS.chmod(0o644)   # the container runs as another user
        print(f"\nSaved {wavlm_emotion.WEIGHTS}. Put temperature {temperature} into app/services/model_registry.py. "
              "Results stored in storage/echo.db are still those of the former classifier.")
        test = {name: scores(model, data[name][0]) for name in TEST}

    print("\nDatasets that were never trained on:")
    total("average", [report(n, test[n], data[n][1], temperature) for n in TEST])


if __name__ == "__main__":
    main()
