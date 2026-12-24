"""
The model that tells voices apart: ResNet293 of the WeSpeaker project (CC BY 4.0), trained on
5,994 speakers of VoxCeleb2. It turns a clip into 256 numbers, which point in a similar direction
for clips of the same person. Of four models tried on our datasets it confused the fewest voices.
"""
import threading

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from transformers.audio_utils import mel_filter_bank, spectrogram, window_function

SOURCE = "Wespeaker/wespeaker-voxceleb-resnet293-LM"
REVISION = "6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83"
SAMPLE_RATE = 16000

_WINDOW = window_function(400, "hamming", periodic=False)
_MEL = mel_filter_bank(257, 80, 20, 8000, SAMPLE_RATE, norm=None, mel_scale="kaldi", triangularize_in_mel_space=True)

_QUIETER_IS_SILENCE = 40    # dB below the loud parts of the clip
_NEVER_HEARD = -80          # dB below the loudest that a file can hold


class _Block(nn.Module):
    """Three convolutions whose result is added to what came in. The names are those of the weights."""
    def __init__(self, given: int, width: int, stride: int):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(given, width, 1, bias=False), nn.BatchNorm2d(width)
        self.conv2, self.bn2 = nn.Conv2d(width, width, 3, stride, 1, bias=False), nn.BatchNorm2d(width)
        self.conv3, self.bn3 = nn.Conv2d(width, 4 * width, 1, bias=False), nn.BatchNorm2d(4 * width)
        self.shortcut = nn.Sequential() if stride == 1 and given == 4 * width else nn.Sequential(
            nn.Conv2d(given, 4 * width, 1, stride, bias=False), nn.BatchNorm2d(4 * width))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = torch.relu(self.bn2(self.conv2(out)))
        return torch.relu(self.bn3(self.conv3(out)) + self.shortcut(x))


class ResNet293(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(1, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32)
        given = 32
        for i, (blocks, width, stride) in enumerate(((10, 32, 1), (20, 64, 2), (64, 128, 2), (3, 256, 2)), start=1):
            layer = []
            for b in range(blocks):
                layer.append(_Block(given, width, stride if b == 0 else 1))
                given = 4 * width
            setattr(self, f"layer{i}", nn.Sequential(*layer))
        self.seg_1 = nn.Linear(2 * given * 10, 256)    # 80 frequencies, halved three times

    def forward(self, sound):
        """`sound`: clips, frames, frequencies"""
        x = torch.relu(self.bn1(self.conv1(sound.transpose(1, 2).unsqueeze(1))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        spread = torch.sqrt(torch.var(x, dim=-1) + 1e-7)
        return self.seg_1(torch.cat((x.mean(dim=-1).flatten(1), spread.flatten(1)), dim=1))


def features(audio: np.ndarray) -> np.ndarray:
    """
    Loudness per frame (100 per second) and frequency as Kaldi computes it, relative to the average
    of the clip. Silence is left out: many recordings are padded with it, which makes voices look
    alike. On SUBESCO, 40% of the answers were wrong with it and 12% are without.
    """
    if len(audio) < 400:
        return np.empty((0, 80), dtype=np.float32)
    frames = spectrogram(audio * 32768.0, _WINDOW, 400, 160, fft_length=512, power=2.0, center=False, preemphasis=0.97,
                         mel_filters=_MEL, log_mel="log", mel_floor=1.192092955078125e-07, remove_dc_offset=True).T
    level = 10 * np.log10(np.lib.stride_tricks.sliding_window_view(audio, 400)[::160].var(axis=1) + 1e-10)[:len(frames)]
    loud = level > max(np.percentile(level, 97) - _QUIETER_IS_SILENCE, _NEVER_HEARD)
    # With the 50 ms before and after, or soft beginnings and ends of words would be cut off
    frames = frames[np.convolve(loud, np.ones(11), "same") > 0.5] if len(loud) >= 11 else frames[loud]
    return (frames - frames.mean(axis=0)).astype(np.float32) if len(frames) else frames.astype(np.float32)


_lock = threading.Lock()
_model = None


def _loaded() -> ResNet293:
    global _model
    if _model is None:
        weights = torch.load(hf_hub_download(SOURCE, "avg_model.pt", revision=REVISION), map_location="cpu", weights_only=True)
        with torch.device("meta"):
            model = ResNet293()
        # The classifier of the 5,994 speakers isn't needed any more
        model.load_state_dict({name: value for name, value in weights.items() if not name.startswith("projection.")}, assign=True)
        _model = model.eval().to("cuda:0" if torch.cuda.is_available() else "cpu")
    return _model


def voice_numbers(sound: np.ndarray) -> np.ndarray:
    """What is typical of the voice in features() of a clip, as 256 numbers. Together they have a length of 1."""
    with _lock, torch.no_grad():
        model = _loaded()
        numbers = model(torch.from_numpy(sound)[None].to(model.seg_1.weight.device))[0].float().cpu().numpy()
    return numbers / np.linalg.norm(numbers)
