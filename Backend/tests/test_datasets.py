"""The catalogue of datasets, their languages, and the script that downloads them."""
import csv
import hashlib
import importlib.util
import io
import re
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile

from app.core.settings import settings
from app.services import dataset_service, languages, metrics
from app.services.dataset_catalog import DATA_DIR, DATASETS

spec = importlib.util.spec_from_file_location("get_datasets", Path(__file__).resolve().parents[1] / "scripts" / "get_datasets.py")
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


def tone(rate=16000, seconds=0.5, format="WAV") -> bytes:
    out = io.BytesIO()
    soundfile.write(out, 0.1 * np.sin(np.arange(int(rate * seconds)) * 0.1), rate, format=format)
    return out.getvalue()


def put_dataset(monkeypatch, folder: Path, name: str, rows: list) -> None:
    folder.mkdir()
    with (folder / "metadata.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setitem(dataset_service.DATASET_PATHS, name, folder / "metadata.csv")
    monkeypatch.setitem(dataset_service.DATASET_BASE_DIRS, name, folder)


@pytest.fixture
def nothing_installed(monkeypatch, tmp_path):
    for name in list(dataset_service.DATASET_PATHS):
        monkeypatch.setitem(dataset_service.DATASET_PATHS, name, tmp_path / "missing" / name)


async def test_only_downloaded_datasets_are_listed(client, nothing_installed, monkeypatch, tmp_path):
    assert (await client.get("/datasets")).json() == []
    put_dataset(monkeypatch, tmp_path / "a", "ravdess", [{"filename": "a.wav", "emotion": "calm"}])
    put_dataset(monkeypatch, tmp_path / "b", "fleurs-ta", [{"filename": "a.flac"}, {"filename": "b.flac"}])
    listed = {d["id"]: d for d in (await client.get("/datasets")).json()}
    assert listed.keys() == {"ravdess", "fleurs-ta"}
    assert (listed["fleurs-ta"]["language"], listed["fleurs-ta"]["files"], listed["fleurs-ta"]["emotions"]) == ("ta", 2, False)
    assert "wav2vec2" in listed["ravdess"]["trained_on"]

    # The complete dataset takes the place of its sample, which old links can still open
    put_dataset(monkeypatch, tmp_path / "c", "ravdess-full", [{"filename": "a.wav", "emotion": "calm"}])
    assert {d["id"] for d in (await client.get("/datasets")).json()} == {"ravdess-full", "fleurs-ta"}
    assert (await client.get("/ravdess/metadata")).status_code == 200


def test_catalogue_is_consistent():
    assert set(downloader.RECIPES) == set(DATASETS) - {"crema-d", "ravdess", "common-voice"}
    assert len({s.directory for s in DATASETS.values()}) == len(DATASETS)
    for dataset in DATASETS.values():
        assert re.fullmatch("[a-z]{2}", dataset.language) and dataset.license and dataset.url.startswith("https://")
        assert dataset.sample_of is None or dataset.sample_of in DATASETS
    for recipe in downloader.RECIPES.values():
        for source in recipe.sources:
            assert source.url.startswith("https://") and re.fullmatch("[0-9a-f]{64}", source.sha256)


# --- Languages ---

def test_a_clip_is_transcribed_in_the_language_of_its_dataset(monkeypatch):
    monkeypatch.setattr(settings, "WHISPER_LANGUAGE", "fr")
    tamil = DATA_DIR / "fleurs-ta" / "1.flac"
    assert languages.language_of(tamil) == "ta"
    assert languages.language_of(DATA_DIR / "crema_d_subset" / "x.wav") == "en"
    assert languages.language_of("uploads/mine.wav") == languages.language_of("uploads/fleurs-ta/1.wav") == "fr"
    # A changed copy keeps the language; the name of an upload says nothing
    assert languages.language_of(f"uploads/1_perturbed_0123abcd{languages.copy_suffix(tamil)}") == "ta"
    assert languages.language_of("uploads/1.ta.wav") == "fr"
    monkeypatch.setattr(settings, "WHISPER_LANGUAGE", "")
    assert languages.copy_suffix("uploads/mine.wav") == ".wav"


async def test_perturbed_copies_keep_the_language(client, monkeypatch, tmp_path):
    from app.services import predictions
    folder = tmp_path / "data" / "fleurs-ta"
    folder.parent.mkdir()
    put_dataset(monkeypatch, folder, "fleurs-ta", [{"filename": "a.wav", "sentence": "x"}])
    (folder / "a.wav").write_bytes(tone())
    monkeypatch.setattr(languages, "DATA_DIR", tmp_path / "data")
    copy = (await client.post("/perturb", json={
        "file_path": "a.wav", "dataset": "fleurs-ta", "perturbations": [{"type": "noise", "params": {"snr_db": 10}}]})).json()
    try:
        assert "_ta_" in predictions.prediction_key("whisper-base", Path(copy["perturbed_file"]))
    finally:
        Path(copy["perturbed_file"]).unlink()


@pytest.mark.parametrize("language, text, words", [
    ("ta", "இது வேதியியல் pH, என!", ["இது", "வேதியியல்", "ph", "என"]),
    ("hi", "यह \"हिन्दी\" है।", ["यह", "हिन्दी", "है"]),
    ("bn", "ডাকাতেরা ঢাল তলোয়ার", 3),
    ("de", "Das schwarze Stück [lacht] Papier.", ["das", "schwarze", "stück", "papier"]),
    ("en", "Don't go… I... see", ["do", "not", "go", "i", "see"])])
def test_words_stay_whole_in_every_language(language, text, words):
    found = metrics.normalise(text, language).split()
    assert len(found) == words if isinstance(words, int) else found == words


# --- Downloads ---

@pytest.fixture
def workshop(monkeypatch, tmp_path):
    """The downloader working in a temporary folder on files that are there already."""
    monkeypatch.setattr("app.services.dataset_catalog.DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(downloader, "DATA_DIR", tmp_path / "data")

    def provide(name: str, *files: bytes, checksums=None):
        recipe = downloader.RECIPES[name]
        contents = dict(zip((f"https://x/{i}" for i in range(len(files))), files))
        monkeypatch.setattr(downloader, "download", lambda source, target: target.write_bytes(contents[source.url]))
        sources = [downloader.Source(url, sha) for url, sha in zip(
            contents, checksums or (hashlib.sha256(f).hexdigest() for f in files))]
        monkeypatch.setitem(downloader.RECIPES, name, recipe._replace(sources=sources))

    def rows(name: str):
        with (tmp_path / "data" / name / "metadata.csv").open(encoding="utf-8") as f:
            return list(csv.DictReader(f))
    provide.rows, provide.data = rows, tmp_path / "data"
    return provide


def zipped(files: dict) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return out.getvalue()


def test_tess_is_read_from_the_names_of_its_files(workshop, tmp_path):
    archive = zipped({"OAF_back_ps.wav": tone(), "OA_bite_neutral.wav": tone(), "YAF_dog_sad.wav": tone(), "../evil.wav": b"", "MANIFEST.TXT": b""})
    (tmp_path / "t.zip").write_bytes(archive)
    workshop("tess", archive, checksums=[downloader.contents_checksum(tmp_path / "t.zip")])
    assert downloader.install("tess") == 3
    rows = {r["filename"]: r for r in workshop.rows("tess")}
    assert (rows["OAF_back_ps.wav"]["emotion"], rows["OAF_back_ps.wav"]["speaker"]) == ("surprise", "older")
    assert (rows["YAF_dog_sad.wav"]["sentence"], rows["YAF_dog_sad.wav"]["duration"]) == ("Say the word dog", "0.50")
    assert sorted(p.name for p in workshop.data.rglob("*") if p.is_file()) == [
        "OAF_back_ps.wav", "OA_bite_neutral.wav", "YAF_dog_sad.wav", "metadata.csv"]


def test_fleurs_becomes_small_files_with_their_sentences(workshop):
    table = "1\t10.wav\tஇது  \"ஒன்று\"\tx\tx\t8000\tFEMALE\n2\t11.wav\tno audio\tx\tx\t8000\tMALE\n".encode()
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name in ("test/10.wav", "test/unknown.wav"):
            member = tarfile.TarInfo(name)
            member.size = len(tone(rate=48000))
            tar.addfile(member, io.BytesIO(tone(rate=48000)))
    workshop("fleurs-ta", table, out.getvalue())
    assert downloader.install("fleurs-ta") == 1
    assert workshop.rows("fleurs-ta") == [{"filename": "10.flac", "sentence": 'இது "ஒன்று"', "gender": "female",
                                           "duration": "0.50", "sample_rate": "16000"}]


def test_a_wrong_download_leaves_nothing_behind(workshop, monkeypatch, capsys):
    workshop("cafe", b"something else", checksums=["0" * 64])
    monkeypatch.setattr("sys.argv", ["get_datasets.py", "cafe"])
    assert downloader.main() == 1
    assert "not the expected file" in capsys.readouterr().err
    assert list(workshop.data.iterdir()) == []


def test_parquet_datasets(workshop, tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet

    def parquet(rows):
        out = io.BytesIO()
        pyarrow.parquet.write_table(pa.Table.from_pylist(rows), out)
        return out.getvalue()

    about = {"transcription": "Bonjour", "gender": "<UNK>", "age": "<UNK>", "audio": {"bytes": tone(format="FLAC"), "path": "x"}}
    workshop("cafe", parquet([{**about, "emotion": "anger", "speaker_id": "cafe_01"}, {**about, "emotion": "anger", "speaker_id": "cafe_01"},
                              {**about, "emotion": "fear", "speaker_id": "f" * 64}, {**about, "emotion": "fear", "speaker_id": "<UNK>"}]))
    assert downloader.install("cafe") == 4
    assert [(r["filename"], r["speaker"], r["gender"]) for r in workshop.rows("cafe")] == [
        ("01_anger_001.flac", "01", ""), ("01_anger_002.flac", "01", ""), ("s001_fear_001.flac", "s001", ""), ("fear_001.flac", "", "")]

    turn = {"speaker": "A", "accent": "Irish English", "l1": "Irish English", "gender": "male"}
    workshop("edacc", parquet([
        {**turn, "text": "YEAH <LAUGH> SURE", "audio": {"bytes": tone(rate=32000), "path": "1.wav"}},
        {**turn, "text": "IGNORE_TIME_SEGMENT_IN_SCORING", "audio": {"bytes": tone(), "path": "4.wav"}},
        {**turn, "text": "<OVERLAP>", "audio": {"bytes": tone(), "path": "2.wav"}},
        {**turn, "text": "A MONOLOGUE", "audio": {"bytes": tone(seconds=31), "path": "3.wav"}}]))
    assert downloader.install("edacc") == 1
    assert (workshop.rows("edacc")[0]["sentence"], workshop.rows("edacc")[0]["sample_rate"]) == ("Yeah sure", "16000")


@pytest.mark.skipif(not (DATA_DIR / "crema-d-full" / "metadata.csv").exists(), reason="datasets not downloaded")
def test_downloaded_datasets_are_complete():
    for name in downloader.RECIPES:
        if downloader.is_installed(name):
            rows = dataset_service.load_metadata(name)
            files = {p.name for p in DATASETS[name].directory.iterdir()} - {"metadata.csv"}
            assert {r["filename"] for r in rows} == files and len(rows) == len(files)
            assert all(float(r["duration"]) > 0 for r in rows)
            assert all(r["emotion"] if DATASETS[name].emotions else r["sentence"] for r in rows)


@pytest.mark.parametrize("predicted, reference", [("the cat sat", "the cat sat down"), ("a b c", "x b"), ("", "hello"), ("same", "Same.")])
def test_counting_word_errors_agrees_with_the_full_comparison(predicted, reference):
    counted, full = metrics.word_errors(predicted, reference), metrics.transcript_metrics(predicted, reference)
    assert counted["words"] == full["word_count_truth"]
    for key in ("word_error_rate", "wrong_words", "missing_words", "extra_words", "exact_match"):
        assert counted[key] == pytest.approx(full[key])
    assert metrics.word_errors("anything", "...") is None
