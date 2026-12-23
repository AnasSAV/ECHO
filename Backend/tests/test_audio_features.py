"""Audio features are computed for real here: no model weights are involved."""
import math

import numpy as np
import soundfile as sf

from app.api import common
from app.services import predictions


async def test_batch_audio_features(client, tmp_path, monkeypatch):
    t = np.arange(22050 * 2) / 22050
    for name, hz in (("low.wav", 220), ("high.wav", 1760)):
        sf.write(tmp_path / name, 0.3 * np.sin(2 * np.pi * hz * t), 22050)
    monkeypatch.setattr(common, "resolve_file", lambda dataset, name, session_id=None: tmp_path / name)

    resp = await client.post("/inferences/audio-frequency-batch",
                             json={"filenames": ["low.wav", "high.wav"], "dataset": "ravdess", "model": "wav2vec2"})
    assert resp.status_code == 200, resp.text
    low, high = [a["features"] for a in resp.json()["individual_analyses"]]
    assert low["duration"] == 2.0
    assert math.isfinite(low["tempo"])
    assert low["spectral_centroid_mean"] < high["spectral_centroid_mean"]


async def test_batches_may_hold_more_than_fifty_files(client, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(common, "resolve_file", lambda dataset, name, session_id=None: tmp_path / name)
    monkeypatch.setattr(predictions, "file_fingerprint", lambda path: f"{tmp_path.name}-{path.name}")
    monkeypatch.setattr(predictions, "extract_audio_frequency_features",
                        lambda path: seen.append(path) or {"duration": float(len(seen)), "tempo": 100.0})
    names = [f"{i}.wav" for i in range(120)]
    url = "/inferences/audio-frequency-batch"

    # As the interface does it: in parts first, then all of them, which takes nothing new
    for start in range(0, 120, 40):
        resp = await client.post(url, json={"filenames": names[start:start + 40], "dataset": "ravdess"})
        assert resp.status_code == 200, resp.text
    body = (await client.post(url, json={"filenames": names, "dataset": "ravdess"})).json()
    assert body["summary"]["total_files"] == 120
    assert body["summary"]["avg_duration"] == 60.5
    assert len(seen) == 120


async def test_batches_need_a_sensible_list(client, monkeypatch):
    monkeypatch.setattr("app.api.common.MAX_BATCH_FILES", 3)
    for path in ("audio-frequency-batch", "wav2vec2-batch", "whisper-batch"):
        for filenames, status, message in (([], 400, "No filenames"), (["a"] * 4, 400, "Maximum 3"),
                                           ("abc", 422, "valid list"), (None, 422, "valid list")):
            resp = await client.post(f"/inferences/{path}", json={"filenames": filenames, "dataset": "ravdess"})
            assert resp.status_code == status
            assert message in resp.text
