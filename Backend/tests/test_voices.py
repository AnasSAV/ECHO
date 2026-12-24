"""Speaker identification: silence, probabilities, privacy, and how the accuracy is measured."""
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.core.database import database
from app.services import voices
from app.services.dataset_service import load_metadata
from app.services.speaker_model import features

DATA = Path(__file__).parents[1] / "data"


def made_up(speakers=12, each=5, spread=0.5, seed=0):
    """Rows and voices of people whose clips differ from each other by `spread`."""
    rng = np.random.default_rng(seed)
    rows, found = [], []
    for s in range(speakers):
        person = rng.standard_normal(256)
        for c in range(each):
            numbers = person + spread * rng.standard_normal(256)
            rows.append({"filename": f"{s}_{c}.wav", "speaker": f"p{s}", "gender": "fm"[s % 2], "emotion": ["calm", "angry"][c % 2]})
            found.append({"voice": (numbers / np.linalg.norm(numbers)).tolist(), "seconds": 3.0})
    return rows, found


def test_silence_changes_nothing():
    rng = np.random.default_rng(0)
    speech = (rng.standard_normal(32000) * np.repeat(rng.uniform(0.05, 0.2, 20), 1600)).astype(np.float32)
    padded = np.concatenate([np.zeros(16000, np.float32), speech, np.zeros(16000, np.float32)])
    assert len(features(speech)) == 198                       # 2 seconds, less than one window
    assert abs(len(features(padded)) - 198) <= 16             # with the 50 ms around it
    assert len(features(np.zeros(16000, np.float32))) == 0
    assert len(features(np.zeros(10, np.float32))) == 0


def test_verdicts():
    def pair(alike, seconds=3.0):
        return voices.compare({"voice": [1.0, 0.0], "seconds": seconds}, {"voice": [alike, 0.0], "seconds": 20.0})
    assert [pair(a)["verdict"] for a in (0.05, 0.3, 0.7)] == ["different", "unclear", "same"]
    assert pair(0.05)["probability"] < 0.05 and pair(0.7)["probability"] > 0.98
    # Short clips of one person are less alike, so the same number says more about them
    assert pair(0.3, 1.0)["probability"] > pair(0.3, 5.0)["probability"] > pair(0.3, 10.0)["probability"]
    assert pair(0.3, 10.0)["probability"] == pair(0.3, 15.0)["probability"]


def test_accuracy_of_clear_and_of_meaningless_voices():
    rows, found = made_up()
    clear = voices.accuracy(rows, found)
    assert (clear["files"], clear["speakers"], clear["nearest"]) == (60, 12, 1.0)
    assert clear["overall"]["right"]["value"] == 1.0
    assert sum(clear["scores"]["same"]) == pytest.approx(1) and sum(clear["scores"]["different"]) == pytest.approx(1)

    rng = np.random.default_rng(1)
    nothing = voices.accuracy(rows, [found[i] for i in rng.permutation(len(found))])
    rate = nothing["overall"]["right"]
    assert rate["low"] <= rate["value"] <= rate["high"] and abs(rate["value"] - 0.5) < 0.08
    assert nothing["nearest"] < 0.3


def test_accuracy_by_group():
    rows, found = made_up()
    # The angry clips of women sound like nobody in particular
    rng = np.random.default_rng(2)
    for row, voice in zip(rows, found):
        if row["gender"] == "f" and row["emotion"] == "angry":
            numbers = rng.standard_normal(256)
            voice["voice"] = (numbers / np.linalg.norm(numbers)).tolist()
    grouped = {g["column"]: g for g in voices.accuracy(rows, found)["grouped"]}
    assert set(grouped) == {"gender", "emotion"}
    rates = {g["name"]: g["same"]["value"] for column in grouped.values() for g in column["groups"]}
    assert rates["m"] == 1 and rates["f"] < 0.5 and rates["calm"] == 1 and rates["angry"] == pytest.approx(0.5)
    assert grouped["gender"]["across"] is None                # nobody is in both
    assert grouped["emotion"]["across"]["same"]["value"] == pytest.approx(0.5)


def test_everyone_counts_the_same():
    rows, found = made_up(speakers=4, each=4)
    more_rows, more = made_up(speakers=1, each=30, seed=9)
    rng = np.random.default_rng(3)
    for voice in more:                                        # one person who is never recognised, with many clips
        voice["voice"] = (lambda x: (x / np.linalg.norm(x)).tolist())(rng.standard_normal(256))
    rows += [{**row, "filename": f"x{i}.wav", "speaker": "x"} for i, row in enumerate(more_rows)]
    assert voices.accuracy(rows, found + more)["overall"]["same"]["value"] == pytest.approx(0.8)


def test_accuracy_needs_people():
    rows, found = made_up(speakers=2)
    assert voices.accuracy(rows, found) is None
    assert voices.accuracy([{"filename": row["filename"]} for row in rows], found) is None


@pytest.fixture
def recordings(tmp_path, monkeypatch):
    """A dataset of the user, whose voices are made up instead of computed."""
    rows, found = made_up(speakers=5, each=4)
    known = {}
    for i, (row, voice) in enumerate(zip(rows, found)):
        sf.write(tmp_path / row["filename"], np.full(100, i / 1000), 16000)
        known[str(tmp_path / row["filename"])] = voice
    calls = []
    monkeypatch.setattr(voices, "_voice_of", lambda path: calls.append(path) or known[path])
    monkeypatch.setattr(voices, "_own", type(voices._own)())
    for module in ("app.services.jobs", "app.api.routes.voices", "app.api.common"):
        monkeypatch.setattr(f"{module}.resolve_file", lambda dataset, name, sid=None: tmp_path / name)
    monkeypatch.setattr("app.api.routes.voices.load_metadata", lambda dataset, sid=None: rows)
    return rows, calls


async def test_the_voices_of_users_are_not_stored(recordings, tmp_path, monkeypatch, temp_database):
    path = tmp_path / "0_0.wav"
    first = await voices.voice(path)
    assert await voices.voice(path) == first and len(recordings[1]) == 1
    assert database().query("SELECT COUNT(*) FROM results")[0][0] == 0
    assert voices.known_voices([path, tmp_path / "0_1.wav"]) == [first, None]

    now = voices.time.monotonic()
    monkeypatch.setattr(voices.time, "monotonic", lambda: now + voices.KEEP_SECONDS + 1)
    assert voices.forget_old() == 1 and not voices._own
    assert voices.known_voices([path]) == [None]


async def test_voices_of_built_in_datasets_are_stored(recordings, tmp_path, monkeypatch, temp_database):
    monkeypatch.setattr(voices, "DATA_DIR", tmp_path)
    path = tmp_path / "0_0.wav"
    first = await voices.voice(path)
    assert not voices._own and voices.known_voices([path]) == [first]
    assert database().query("SELECT COUNT(*) FROM results")[0][0] == 1


async def test_the_api(client, recordings):
    rows, _ = recordings
    files = [row["filename"] for row in rows]
    clip = {"dataset": "mine", "dataset_file": "2_1.wav"}

    answer = (await client.post("/voices/compare", json={"first": clip, "second": {**clip, "dataset_file": "2_3.wav"}})).json()
    assert answer["verdict"] == "same" and answer["seconds"] == [3, 3]
    answer = (await client.post("/voices/compare", json={"first": clip, "second": {**clip, "dataset_file": "4_0.wav"}})).json()
    assert answer["verdict"] == "different"
    assert (await client.post("/voices/compare", json={"first": clip, "second": {}})).status_code == 400

    ask = {"dataset": "mine", "files": files}
    assert (await client.post("/voices/accuracy", json=ask)).status_code == 400
    job = (await client.post("/jobs", json={"kind": "voices", "model": "whisper-base", **ask})).json()
    while job["state"] == "running":
        job = (await client.get(f"/jobs/{job['id']}")).json()
    assert (job["done"], job["failed"]) == (20, 0)

    found = (await client.post("/voices/search", json={**ask, "clip": clip, "count": 5})).json()
    assert (found["searched"], found["speaker"], found["same_searched"]) == (19, "p2", 3)
    assert {m["filename"] for m in found["matches"][:3]} == {"2_0.wav", "2_2.wav", "2_3.wav"}
    assert [m["is_same"] for m in found["matches"]] == [True] * 3 + [False] * 2
    result = (await client.post("/voices/accuracy", json=ask)).json()
    assert result["overall"]["right"]["value"] == 1 and result["speakers"] == 5


async def test_too_little_speech(client, tmp_path, monkeypatch):
    sf.write(tmp_path / "a.wav", np.zeros(16000), 16000)
    monkeypatch.setattr("app.api.common.resolve_file", lambda dataset, name, sid=None: tmp_path / name)
    clip = {"dataset": "mine", "dataset_file": "a.wav"}
    answer = await client.post("/voices/compare", json={"first": clip, "second": clip})
    assert answer.status_code == 422 and "half a second" in answer.json()["detail"]


@pytest.mark.models
def test_real_voices():
    rows = load_metadata("ravdess")
    result = voices.accuracy(rows, [voices._voice_of(str(DATA / "ravdess_subset" / row["filename"])) for row in rows])
    assert result["overall"]["right"]["value"] > 0.85 and result["nearest"] > 0.9
