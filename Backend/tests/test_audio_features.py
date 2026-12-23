"""Audio features are computed for real here: no model weights are involved."""
import math

import numpy as np
import soundfile as sf

from app.api.routes import audio_features


async def test_batch_audio_features(client, tmp_path, monkeypatch):
    t = np.arange(22050 * 2) / 22050
    for name, hz in (("low.wav", 220), ("high.wav", 1760)):
        sf.write(tmp_path / name, 0.3 * np.sin(2 * np.pi * hz * t), 22050)
    monkeypatch.setattr(audio_features, "resolve_file", lambda dataset, name, session_id=None: tmp_path / name)

    resp = await client.post("/inferences/audio-frequency-batch",
                             json={"filenames": ["low.wav", "high.wav"], "dataset": "ravdess", "model": "wav2vec2"})
    assert resp.status_code == 200, resp.text
    low, high = [a["features"] for a in resp.json()["individual_analyses"]]
    assert low["duration"] == 2.0
    assert math.isfinite(low["tempo"])
    assert low["spectral_centroid_mean"] < high["spectral_centroid_mean"]
