"""
Regression tests for features that were broken: perturbations (load/save, pitch shift,
time stretch direction, frequency masking), the saliency lookup route and Range requests.
"""
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from app.core.cache_keys import file_fingerprint
from app.core.file_responses import _parse_range
from app.core.redis import record_upload
from app.core.security import UPLOAD_DIR
from app.api.routes.saliency import SALIENCY_SCHEMA_VERSION
from app.services import pertubation_service as ps, results

SR = 16000
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _tone(freq=440.0, seconds=1.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _dominant_freq(signal, sr=SR):
    spectrum = np.abs(np.fft.rfft(signal))
    return np.fft.rfftfreq(len(signal), 1 / sr)[np.argmax(spectrum)]


@pytest.fixture
def uploads():
    created = []

    def make(audio=None, suffix=".wav", sr=SR):
        path = UPLOAD_DIR / f"{uuid.uuid4()}{suffix}"
        sf.write(path, _tone() if audio is None else audio, sr)
        created.append(path)
        return path

    before = set(UPLOAD_DIR.iterdir())
    yield make
    for p in set(UPLOAD_DIR.iterdir()) - before:
        if p.is_file():
            p.unlink(missing_ok=True)


# --- Perturbation transforms ---------------------------------------------------------

def test_pitch_shift_changes_pitch():
    wave = torch.from_numpy(_tone(440.0)).unsqueeze(0)
    shifted = ps.apply_pitch_shift(wave, SR, 6)
    expected = 440.0 * 2 ** (6 / 12)
    assert _dominant_freq(shifted[0].numpy()) == pytest.approx(expected, rel=0.03)
    assert shifted.shape[-1] == wave.shape[-1]


def test_pitch_shift_is_clamped():
    wave = torch.from_numpy(_tone(440.0)).unsqueeze(0)
    shifted = ps.apply_pitch_shift(wave, SR, 24)
    assert _dominant_freq(shifted[0].numpy()) == pytest.approx(440.0 * 2 ** (6 / 12), rel=0.03)


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_time_stretch_follows_ui_duration_semantics(factor):
    # UI: 50% = "2x faster" (half as long), 200% = "2x slower" (twice as long)
    wave = torch.from_numpy(_tone(440.0, 1.0)).unsqueeze(0)
    stretched = ps.apply_time_stretch(wave, factor, SR)
    assert stretched.shape[-1] == pytest.approx(wave.shape[-1] * factor, rel=0.02)
    assert _dominant_freq(stretched[0].numpy()) == pytest.approx(440.0, rel=0.03)


def test_frequency_masking_removes_band_completely():
    mix = _tone(300.0) + _tone(1500.0)
    wave = torch.from_numpy(mix).unsqueeze(0)
    masked = ps.apply_frequency_masking(wave, SR, 1000, 2000)[0].numpy()
    spectrum = np.abs(np.fft.rfft(masked))
    freqs = np.fft.rfftfreq(len(masked), 1 / SR)
    band = (freqs >= 1000) & (freqs <= 2000)
    assert spectrum[band].max() < 1e-3 * spectrum.max()
    assert _dominant_freq(masked) == pytest.approx(300.0, abs=2)
    assert masked.shape[-1] == wave.shape[-1]


def test_stereo_is_preserved():
    stereo = torch.from_numpy(np.stack([_tone(440.0), _tone(660.0)]))
    assert ps.apply_pitch_shift(stereo, SR, 2).shape[0] == 2
    assert ps.apply_time_stretch(stereo, 0.8, SR).shape[0] == 2


def test_failures_are_reported_not_hidden():
    wave = torch.from_numpy(_tone()).unsqueeze(0)
    out, applied = ps.apply_perturbations(wave, SR, [
        {"type": "time_stretch", "params": {"stretch_factor": 0}},
        {"type": "time_stretch", "params": {"stretch_factor": 100}},
        {"type": "noise", "params": {"noise_level": 0.01}},
    ])
    assert [effect["status"] for effect in applied] == ["failed", "failed", "applied"]


def test_perturb_and_save_reads_mp3_and_writes_wav(uploads, tmp_path):
    src = DATA_DIR / "common_voice_valid_dev" / "sample-000179.mp3"
    if not src.exists():
        pytest.skip("Common Voice subset not present")
    upload = UPLOAD_DIR / f"{uuid.uuid4()}.mp3"
    shutil.copy(src, upload)
    try:
        result = ps.perturb_and_save(str(upload), [{"type": "noise", "params": {"noise_level": 0.01}}],
                                     output_dir=str(tmp_path))
        assert result["success"], result.get("error")
        out = Path(result["perturbed_file"])
        assert out.suffix == ".wav" and out.exists()
        info = sf.info(out)
        assert info.samplerate == result["sample_rate"]
        assert info.duration == pytest.approx(result["duration_ms"] / 1000, abs=0.01)
    finally:
        upload.unlink(missing_ok=True)


# --- /perturb end to end (runs in a worker thread, where signal-based timeouts failed) ---

async def test_perturb_route_applies_every_perturbation(client, uploads):
    src = uploads(_tone(440.0, 1.0))
    perturbations = [
        {"type": "pitch_shift", "params": {"pitch_shift_semitones": 3}},
        {"type": "time_stretch", "params": {"stretch_factor": 0.5}},
        {"type": "time_masking", "params": {"mask_start_percent": 0, "mask_end_percent": 10}},
        {"type": "frequency_masking", "params": {"mask_freq_start": 3000, "mask_freq_end": 4000}},
        {"type": "noise", "params": {"noise_level": 0.001}},
    ]
    r = await client.post("/perturb", json={"file_path": f"uploads/{src.name}", "perturbations": perturbations})
    assert r.status_code == 200, r.text
    body = r.json()
    assert [p["status"] for p in body["applied_perturbations"]] == ["applied"] * 5
    assert body["duration_ms"] == pytest.approx(500, abs=20)

    out, sr = sf.read(UPLOAD_DIR / body["filename"])
    expected = 440.0 * 2 ** (3 / 12)
    assert _dominant_freq(out[int(0.1 * sr):]) == pytest.approx(expected, rel=0.03)
    # The perturbed copy belongs to this session
    assert body["filename"] in [f["file_id"] for f in (await client.get("/upload/list")).json()["files"]]


async def test_perturb_missing_file_is_404_not_500(client):
    r = await client.post("/perturb", json={"file_path": "uploads/missing.wav", "perturbations": []})
    assert r.status_code == 404


# --- Saliency lookup -------------------------------------------------------------------

async def test_saliency_get_finds_results_stored_by_generate(client, uploads):
    src = uploads()
    payload = {"model": "wav2vec2", "method": "gradcam", "segments": [], "total_duration": 1.0,
               "analysed_duration": 1.0, "target": "the emotion \"happy\""}
    key = f"saliency_{SALIENCY_SCHEMA_VERSION}_wav2vec2_gradcam_{file_fingerprint(src)}"
    results.put("saliency", key, payload, src)

    r = await client.get(f"/saliency/gradcam/wav2vec2/{src.name}")
    assert r.status_code == 200 and r.json()["total_duration"] == 1.0
    assert (await client.get(f"/saliency/lime/wav2vec2/{src.name}")).status_code == 404
    assert (await client.get("/saliency/gradcam/wav2vec2/%2E%2E")).status_code == 404


# --- Range requests -------------------------------------------------------------------

@pytest.mark.parametrize("header,expected", [
    ("bytes=0-99", (0, 99)),
    ("bytes=100-", (100, 999)),
    ("bytes=-100", (900, 999)),
    ("bytes=-5000", (0, 999)),
    ("bytes=990-2000", (990, 999)),
    ("bytes=0-1,5-9", None),   # multi-range: ignored, whole file served
    ("items=0-1", None),
])
def test_parse_range(header, expected):
    assert _parse_range(header, 1000) == expected


@pytest.mark.parametrize("header", ["bytes=1000-", "bytes=5-2", "bytes=-0"])
def test_parse_range_unsatisfiable(header):
    with pytest.raises(ValueError):
        _parse_range(header, 1000)


async def test_upload_file_supports_ranges(client, uploads):
    src = uploads()
    data = src.read_bytes()
    url = f"/upload/file/{src.name}"
    await record_upload((await client.get("/session")).json()["sid"], src.name)

    full = await client.get(url)
    assert full.status_code == 200 and full.content == data
    assert full.headers["accept-ranges"] == "bytes"

    r = await client.get(url, headers={"Range": "bytes=10-19"})
    assert r.status_code == 206 and r.content == data[10:20]
    assert r.headers["content-range"] == f"bytes 10-19/{len(data)}"

    r = await client.get(url, headers={"Range": "bytes=-100"})
    assert r.status_code == 206 and r.content == data[-100:]

    r = await client.get(url, headers={"Range": f"bytes={len(data)}-"})
    assert r.status_code == 416 and r.headers["content-range"] == f"bytes */{len(data)}"

    r = await client.head(url, headers={"Range": "bytes=0-9"})
    assert r.status_code == 206 and r.headers["content-length"] == "10"


async def test_dataset_file_supports_suffix_ranges(client):
    path = DATA_DIR / "ravdess_subset" / "03-01-01-01-01-01-16.wav"
    if not path.exists():
        pytest.skip("RAVDESS subset not present")
    data = path.read_bytes()
    r = await client.get("/ravdess/file/03-01-01-01-01-01-16.wav", headers={"Range": "bytes=-100"})
    assert r.status_code == 206 and r.content == data[-100:]
