"""Results by group: which groups there are, and when a difference is one."""
import numpy as np
import pytest

from app.services import groups


def dataset(speakers=40, clips=25, **columns):
    """Clips named <speaker>_<clip>.wav; each column gives the value of a speaker."""
    return [{"filename": f"clips/{s}_{c}.wav", "speaker": f"s{s}", **{k: of(s) for k, of in columns.items()}}
            for s in range(speakers) for c in range(clips)]


def emotions(rows, chance_of_error, seed=0):
    rng = np.random.default_rng(seed)
    return [{"filename": r["filename"].split("/")[1], "correct": bool(rng.random() >= chance_of_error(r))} for r in rows]


def of(results, column):
    return next(r for r in results if r["column"] == column)


def verdicts(result):
    return {g["name"]: g["verdict"] for g in result["groups"]}


def test_columns_that_make_groups():
    rows = dataset(age=lambda s: 20 + s, gender=lambda s: "unknown" if s == 0 else "mf"[s % 2], country=lambda s: "LK", note=lambda s: "")
    for i, row in enumerate(rows):
        row.update(sentence="hi", size=str(1000 + i), duration=f"{1 + i / 100:.2f}", clip_id=f"x{i}")
    splits = {s.column: s for s in groups.splits(rows)}
    assert splits.keys() == {"speaker", "age", "gender", "duration"}
    assert splits["age"].names == ["20–29", "30–39", "40–49", "50–59"]
    assert splits["gender"].names == ["f", "m"] and "0_0.wav" not in splits["gender"].group_of
    assert len(splits["duration"].names) == 4 and splits["duration"].names[0].endswith(" s")
    assert {len(s.group_of) for s in splits.values()} == {1000, 975}
    assert splits["duration"].group_of["39_24.wav"] == 3   # the longest belongs to the last range


def test_a_real_difference_is_found():
    rows = dataset(gender=lambda s: "mf"[s % 2])
    result = of(groups.group_results(False, emotions(rows, lambda r: 0.5 if r["gender"] == "m" else 0.2), rows), "gender")
    assert verdicts(result) == {"m": "worse", "f": "better"}
    worst = result["groups"][0]
    assert (worst["name"], worst["files"], worst["speakers"]) == ("m", 500, 20)
    assert worst["low"] < 0.5 < worst["high"]
    assert result["members"][0] == 0 and result["members"][25] == 1


def test_differences_between_people_are_not_blamed_on_their_group():
    """Three speakers per accent who differ among themselves: many clips, but little about accents."""
    rows = dataset(speakers=24, clips=200, accent=lambda s: f"accent {s % 8}")
    alarms = 0
    for seed in range(40):
        skill = np.random.default_rng(seed).uniform(0.2, 0.6, 24)
        files = emotions(rows, lambda r: skill[int(r["speaker"][1:])], seed)
        results = groups.group_results(False, files, rows)
        alarms += any(v in ("worse", "better") for v in verdicts(of(results, "accent")).values())
        assert "worse" in verdicts(of(results, "speaker")).values()   # they do differ from each other
    assert alarms <= 5


def test_a_few_good_files_prove_nothing():
    rows = dataset(speakers=3, clips=2, kind=lambda s: "a") + dataset(gender=lambda s: "f", kind=lambda s: "b")[200:]
    files = emotions(rows, lambda r: 0 if r["kind"] == "a" else 0.4)
    result = of(groups.group_results(False, files, rows), "kind")
    small = next(g for g in result["groups"] if g["name"] == "a")
    assert (small["error_rate"], small["verdict"]) == (0, "unclear")
    assert small["high"] > 0.4


def test_a_single_speaker_has_no_range():
    rows = dataset(speakers=2, clips=50, gender=lambda s: "mf"[s])
    results = groups.group_results(False, emotions(rows, lambda r: 0.9 if r["gender"] == "m" else 0.1), rows)
    assert verdicts(of(results, "gender")) == {"m": "too_few", "f": "too_few"}
    assert of(results, "gender")["groups"][0]["low"] is None
    assert verdicts(of(results, "speaker")) == {"s0": "worse", "s1": "better"}


def test_word_errors_count_per_word():
    rows = [{"filename": f"{i}.wav", "accent": "a" if i < 5 else "b"} for i in range(10)]
    files = [{"filename": f"{i}.wav", "words": 10 if i else 100, "wrong_words": 1, "missing_words": 0, "extra_words": i % 2} for i in range(10)]
    first, second = sorted(of(groups.group_results(True, files, rows), "accent")["groups"], key=lambda g: g["name"])
    assert first["error_rate"] == pytest.approx(7 / 140) and second["error_rate"] == pytest.approx(8 / 50)
    assert first["speakers"] is None


def test_an_endless_repetition_does_not_decide_the_comparison():
    rows = dataset(speakers=20, clips=10, accent=lambda s: "ab"[s % 2])
    files = [{"filename": r["filename"].split("/")[1], "words": 5, "wrong_words": 1, "missing_words": 0, "extra_words": 0} for r in rows]
    files[0]["extra_words"] = 400
    result = of(groups.group_results(True, files, rows), "accent")
    assert set(verdicts(result).values()) == {"unclear"}
    assert result["groups"][0]["error_rate"] == pytest.approx(104 / 500)
    assert result["error_rate"] == pytest.approx(204 / 1000)


async def test_groups_are_part_of_the_results(client, tmp_path, monkeypatch):
    from app.services import dataset_service, predictions
    rows = ["filename,emotion,gender"]
    for i in range(12):
        (tmp_path / f"{i}.wav").write_bytes(bytes([i]))
        rows.append(f"{i}.wav,happy,{'female' if i % 2 else 'male'}")
    (tmp_path / "m.csv").write_text("\n".join(rows))
    monkeypatch.setitem(dataset_service.DATASET_BASE_DIRS, "crema-d", tmp_path)
    monkeypatch.setitem(dataset_service.DATASET_PATHS, "crema-d", tmp_path / "m.csv")
    url = "/evaluation?model=wav2vec2&dataset=crema-d"
    assert (await client.get(url)).json()["grouped"] == []

    monkeypatch.setitem(predictions.MODEL_FUNCTIONS, "wav2vec2", lambda path: {
        "predicted_emotion": "happy", "confidence": 1.0, "probabilities": {"happy": 1.0, "sad": 0.0}})
    for i in range(12):
        await client.post("/inferences/run", json={"model": "wav2vec2", "dataset": "crema-d", "dataset_file": f"{i}.wav"})
    body = (await client.get(url)).json()
    assert [g["column"] for g in body["grouped"]] == ["gender"]
    assert len(body["grouped"][0]["members"]) == len(body["files"]) == 12
