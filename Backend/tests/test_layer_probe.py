"""What a model has learned: that knowledge is found where it is, and not where it isn't."""
import base64

import numpy as np
import pytest
import soundfile as sf

from app.services import layer_probe, predictions

LAYERS, SIZE = 3, 40


def clips(speakers=30, each=8, seed=0):
    """
    Clips of a made-up model. Layer 0 is noise, layer 1 knows the emotion, layer 2 the speaker's
    voice (and with it the gender). Nothing knows the city.
    """
    rng = np.random.default_rng(seed)
    emotions, voices = rng.normal(size=(3, SIZE)), rng.normal(size=(speakers, SIZE))
    male, city = np.arange(speakers) % 2, rng.permutation(np.arange(speakers) % 2)
    voices += np.outer(male * 2 - 1, rng.normal(size=SIZE))
    rows, stored = [], []
    for s in range(speakers):
        for c in range(each):
            e = rng.integers(3)
            layers = rng.normal(size=(LAYERS, SIZE)) * 0.8
            layers[1] += emotions[e]
            layers[2] += voices[s]
            rows.append({"filename": f"{s}_{c}.wav", "speaker": f"s{s}", "emotion": ["angry", "calm", "sad"][e],
                         "gender": ["female", "male"][male[s]], "city": ["Galle", "Kandy"][city[s]], "text": f"text {s} {c}"})
            stored.append(pack(layers, [rng.uniform(1, 5), rng.uniform(-40, -10), male[s] * -8 + rng.normal()]))
    return rows, stored


def pack(layers, sound):
    scale = np.abs(layers).max(axis=1)
    return {"shape": list(layers.shape), "scale": scale.tolist(), "sound": [float(x) for x in sound],
            "layers": base64.b64encode((layers / scale[:, None]).astype("<f2").tobytes()).decode()}


def scores(result, name):
    prop = next(p for p in result["properties"] if p["name"] == name)
    return prop, [layer["score"] for layer in prop["layers"]]


@pytest.fixture(scope="module")
def result():
    return layer_probe.probe(*clips())


def test_knowledge_is_found_in_its_layer(result):
    assert (result["files"], result["speakers"], result["layer_count"]) == (240, 30, 3)
    prop, emotion = scores(result, "emotion")
    assert emotion[1] > 0.95 and max(emotion[0], emotion[2]) < prop["chance"] < 0.5
    assert prop["guessing"] == pytest.approx(1 / 3) and prop["values"] == ["angry", "calm", "sad"] and prop["new_speakers"]
    prop, speaker = scores(result, "speaker")
    assert speaker[2] > 0.95 and speaker[0] < prop["chance"] and not prop["new_speakers"]
    prop, gender = scores(result, "gender")
    assert gender[2] > prop["chance"] > gender[0]
    assert prop["from_sound"] > 0.95      # men have lower voices here
    for prop in result["properties"]:
        assert all(layer["low"] <= layer["score"] <= layer["high"] for layer in prop["layers"])


def test_knowing_the_speakers_is_not_knowing_about_them(result):
    """The voices tell perfectly who lives where, but only for people who were heard before."""
    prop, city = scores(result, "city")
    assert max(city) < prop["chance"]


def test_sentences_that_differ_are_no_property(result):
    assert {p["name"] for p in result["properties"]} == {"speaker", "emotion", "gender", "city", "duration", "loudness", "pitch"}


def test_chance_is_called_knowledge_rarely():
    rows, stored = clips(speakers=20, each=4)
    rng = np.random.default_rng(1)
    found = 0
    for _ in range(40):
        of = rng.permutation(np.arange(20) % 2)
        labelled = [{"filename": r["filename"], "speaker": r["speaker"], "club": f"c{of[int(r['speaker'][1:])]}"} for r in rows]
        prop, club = scores(layer_probe.probe(labelled, stored), "club")
        found += max(club) > prop["chance"]
    assert found <= 6      # 2 are expected; more than 6 happen in 1% of cases


def test_values_that_cannot_be_tested_are_left_out():
    rows, stored = clips()
    for i, row in enumerate(rows):
        speaker = int(row["speaker"][1:])
        # "Ceylon" is spoken by one person, "rare" by several but seldom
        row["accent"] = "Ceylon" if speaker == 0 else "rare" if i in (9, 17, 25) else "unknown" if speaker == 1 else ["North", "South"][speaker % 2]
        row["age"] = str(20 + speaker)
    result = layer_probe.probe(rows, stored)
    prop, _ = scores(result, "accent")
    assert prop["values"] == ["North", "South"] and prop["left_out"] == ["Ceylon", "rare"]
    assert prop["files"] < 240 and prop["speakers"] == 28
    age, _ = scores(result, "age")
    assert age["values"] is None and age["guessing"] == 0


def test_without_speakers_clips_are_compared():
    rows, stored = clips()
    result = layer_probe.probe([{k: v for k, v in row.items() if k != "speaker"} for row in rows], stored)
    prop, _ = scores(result, "emotion")
    assert result["speakers"] is None and prop["speakers"] is None and not prop["new_speakers"]


def test_packing_keeps_the_values():
    layers = np.random.default_rng(0).normal(size=(4, 9)) * np.array([[1e5], [1], [1e-4], [3]])
    assert np.allclose(layer_probe.unpack(pack(layers, [1, 2, 3])), layers, rtol=2e-3, atol=1e-3 * np.abs(layers).max(1, keepdims=True))


def test_how_a_clip_sounds():
    t = np.arange(32000) / 16000
    low, high = (layer_probe._sound(0.5 * np.sin(2 * np.pi * f * t).astype(np.float32)) for f in (100, 200))
    assert low[0] == 2 and low[1] == pytest.approx(high[1], abs=0.5)
    assert high[2] - low[2] == pytest.approx(12, abs=0.5)       # an octave
    assert np.isfinite(layer_probe._sound(np.zeros(100, dtype=np.float32))).all()


async def test_the_api_uses_what_a_job_has_computed(client, monkeypatch, tmp_path):
    rows, stored = clips(speakers=20, each=4)
    known = {}
    for i, (row, layers) in enumerate(zip(rows, stored)):
        path = tmp_path / row["filename"]
        sf.write(path, np.full(100, i / 1000), 16000)
        known[str(path)] = layers
    for module in ("app.services.jobs", "app.api.routes.probe"):
        monkeypatch.setattr(f"{module}.resolve_file", lambda dataset, name, sid=None: tmp_path / name)
    monkeypatch.setattr("app.api.routes.probe.load_metadata", lambda dataset, sid=None: rows)
    monkeypatch.setattr(predictions, "layers_of_clip", lambda path, model: known[path])

    ask = {"model": "whisper-base", "dataset": "x", "files": [row["filename"] for row in rows]}
    answer = await client.post("/probe", json=ask)
    assert answer.status_code == 400 and "At least 50 clips" in answer.json()["detail"]
    job = (await client.post("/jobs", json={"kind": "layers", **ask})).json()
    while job["state"] == "running":
        job = (await client.get(f"/jobs/{job['id']}")).json()
    assert (job["done"], job["failed"]) == (80, 0)
    result = (await client.post("/probe", json=ask)).json()
    assert result["files"] == 80 and {"emotion", "gender"} <= {p["name"] for p in result["properties"]}


@pytest.mark.models
@pytest.mark.parametrize("model, layers, size", [("whisper-base", 7, 512), ("wavlm", 25, 1024), ("wav2vec2", 25, 1024)])
def test_layers_of_real_models(model, layers, size):
    from pathlib import Path
    clip = next((Path(__file__).parents[1] / "data" / "ravdess_subset").rglob("*.wav"))
    stored = layer_probe.layers_of_clip(str(clip), model)
    assert stored["shape"] == [layers, size]
    last = layer_probe.unpack(stored)[-1]
    assert np.isfinite(last).all()
    if model != "wavlm":      # which averages all layers for its embedding
        extract = predictions.extract_whisper_embeddings if model == "whisper-base" else predictions.extract_wav2vec2_embeddings
        assert np.corrcoef(last, extract(str(clip), model))[0, 1] > 0.999
