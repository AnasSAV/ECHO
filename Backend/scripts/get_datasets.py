#!/usr/bin/env python3
"""
Download datasets into Backend/data. The samples come from get_datasets.sh; these are complete.

    python scripts/get_datasets.py                  # what there is, its size and licence
    python scripts/get_datasets.py crema-d-full tess
    python scripts/get_datasets.py all

Needs the backend's packages and, for most datasets, `pip install pyarrow`. Datasets that are
there already are skipped. Every download is compared with a known checksum.
"""
import argparse
import csv
import hashlib
import io
import re
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Iterator, List, NamedTuple, Tuple

import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.dataset_catalog import DATA_DIR, DATASETS  # noqa: E402

Clip = Tuple[str, bytes, dict]      # file name, contents, and what is known about it
MAX_SECONDS = 30                    # Whisper's window; a few conversations in EdAcc have longer turns
_ATTEMPTS = 4


class Source(NamedTuple):
    url: str
    sha256: str      # of the download, or of the list of its contents where the archive is made on request


class Recipe(NamedTuple):
    sources: List[Source]
    clips: Callable[..., Iterator[Clip]]
    megabytes: int   # to download


# --- Downloads ---

def download(source: Source, target: Path) -> None:
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(source.url, timeout=60) as response, target.open("wb") as f:
                shutil.copyfileobj(response, f, 1024 * 1024)
            return
        except OSError:
            if attempt == _ATTEMPTS:
                raise
            time.sleep(3 * attempt)


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def contents_checksum(path: Path) -> str:
    """Of the names and contents of a zip's audio files, whatever their order and dates."""
    with zipfile.ZipFile(path) as z:
        entries = sorted(f"{i.filename} {i.CRC:08x} {i.file_size}" for i in z.infolist() if i.filename.endswith(".wav"))
    return hashlib.sha256("\n".join(entries).encode()).hexdigest()


# --- What is in them ---

def _known(value) -> str:
    value = str(value or "").strip()
    return "" if value in ("<UNK>", "None") else value


def _flac(audio: bytes, rate: int = 16000) -> bytes:
    """16 bit FLAC at the rate the models use, for recordings that come in a needlessly large form."""
    samples, sample_rate = soundfile.read(io.BytesIO(audio), dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if sample_rate != rate:
        import librosa
        samples = librosa.resample(samples, orig_sr=sample_rate, target_sr=rate)
    out = io.BytesIO()
    soundfile.write(out, samples, rate, format="FLAC", subtype="PCM_16")
    return out.getvalue()


def _parquet_rows(path: Path) -> Iterator[dict]:
    try:
        import pyarrow.parquet
    except ImportError:
        raise SystemExit("This dataset needs pyarrow: pip install pyarrow")
    for batch in pyarrow.parquet.ParquetFile(path).iter_batches(200):
        yield from batch.to_pylist()


def cameo(path: Path) -> Iterator[Clip]:
    """One corpus of the CAMEO collection. Its files are named by checksum, so they get readable names."""
    numbers, speakers = Counter(), {}
    for row in _parquet_rows(path):
        speaker = _known(row["speaker_id"]).split("_", 1)[-1]
        if len(speaker) > 20:       # Emozionalmente has checksums for its 431 speakers, too
            speaker = speakers.setdefault(speaker, f"s{len(speakers) + 1:03d}")
        gender, emotion = _known(row["gender"]), row["emotion"]
        group = "_".join(filter(None, (speaker or gender, emotion)))
        numbers[group] += 1
        yield f"{group}_{numbers[group]:03d}.flac", row["audio"]["bytes"], {
            "emotion": emotion, "sentence": row["transcription"], "speaker": speaker, "gender": gender, "age": _known(row["age"])}


def tess(path: Path) -> Iterator[Clip]:
    with zipfile.ZipFile(path) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            match = re.fullmatch(r"([OY]A)F?_(\w+)_(angry|disgust|fear|happy|neutral|ps|sad)\.wav", Path(info.filename).name)
            if match:
                speaker, word, emotion = match.groups()
                yield Path(info.filename).name, z.read(info), {
                    "emotion": "surprise" if emotion == "ps" else emotion, "sentence": f"Say the word {word}",
                    "speaker": {"OA": "older", "YA": "younger"}[speaker], "gender": "female",
                    "age": {"OA": "64", "YA": "26"}[speaker]}


_EMODB_SENTENCES = {
    "a01": "Der Lappen liegt auf dem Eisschrank.", "a02": "Das will sie am Mittwoch abgeben.",
    "a04": "Heute abend könnte ich es ihm sagen.", "a05": "Das schwarze Stück Papier befindet sich da oben neben dem Holzstück.",
    "a07": "In sieben Stunden wird es soweit sein.", "b01": "Was sind denn das für Tüten, die da unter dem Tisch stehen?",
    "b02": "Sie haben es gerade hochgetragen und jetzt gehen sie wieder runter.",
    "b03": "An den Wochenenden bin ich jetzt immer nach Hause gefahren und habe Agnes besucht.",
    "b09": "Ich will das eben wegbringen und dann mit Karl was trinken gehen.",
    "b10": "Die wird auf dem Platz sein, wo wir sie immer hinlegen."}


def emodb(path: Path) -> Iterator[Clip]:
    with zipfile.ZipFile(path) as z:
        def table(name: str) -> List[dict]:
            return list(csv.DictReader(io.TextIOWrapper(z.open(f"emodb_2.0/{name}.csv"), encoding="utf-8")))
        speakers = {row["speaker"]: row for row in table("db.speaker")}
        files = {row["file"]: row for row in table("db.files")}
        for row in table("db.emotion"):
            about = files[row["file"]]
            speaker = speakers[about["speaker"]]
            yield Path(row["file"]).name, z.read(f"emodb_2.0/{row['file']}"), {
                "emotion": row["emotion"], "sentence": _EMODB_SENTENCES[about["transcription"]],
                "speaker": about["speaker"], "gender": speaker["gender"], "age": speaker["age"]}


def librispeech(path: Path) -> Iterator[Clip]:
    for row in _parquet_rows(path):
        yield f"{row['id']}.flac", row["audio"]["bytes"], {
            "sentence": row["text"].capitalize(), "speaker": str(row["speaker_id"]), "chapter": str(row["chapter_id"])}


def edacc(*paths: Path) -> Iterator[Clip]:
    for path in paths:
        for row in _parquet_rows(path):
            # Passages that can't be scored, and sounds other than speech (<LAUGH>, <OVERLAP>, ...)
            if row["text"].strip().upper() == "IGNORE_TIME_SEGMENT_IN_SCORING":
                continue
            text = " ".join(re.sub(r"<[^>]*>", " ", row["text"]).split())
            if text and soundfile.info(io.BytesIO(row["audio"]["bytes"])).duration <= MAX_SECONDS:
                yield f"{Path(row['audio']['path']).stem}.flac", _flac(row["audio"]["bytes"]), {
                    "sentence": text.capitalize(), "speaker": row["speaker"], "accent": row["accent"],
                    "first_language": row["l1"], "gender": row["gender"]}


def fleurs(table: Path, archive: Path) -> Iterator[Clip]:
    rows = {}
    for line in table.read_text(encoding="utf-8").splitlines():
        _, name, sentence, _, _, _, gender = line.split("\t")
        rows[name] = {"sentence": " ".join(sentence.split()), "gender": gender.lower()}
    with tarfile.open(archive) as tar:
        for member in tar:
            name = Path(member.name).name
            if member.isfile() and name in rows:
                yield f"{Path(name).stem}.flac", _flac(tar.extractfile(member).read()), rows.pop(name)


# --- Where they come from ---

_HF = "https://huggingface.co/datasets"


def _cameo(name: str, megabytes: int, sha256: str) -> Recipe:
    return Recipe([Source(f"{_HF}/amu-cai/CAMEO/resolve/38e9e968deb4636377e76b28bbb2062f92b898ab/data/{name}-00000-of-00001.parquet",
                          sha256)], cameo, megabytes)


def _fleurs(language: str, megabytes: int, table: str, archive: str) -> Recipe:
    base = f"{_HF}/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/{language}"
    return Recipe([Source(f"{base}/test.tsv", table), Source(f"{base}/audio/test.tar.gz", archive)], fleurs, megabytes)


def _librispeech(kind: str, megabytes: int, sha256: str) -> Recipe:
    return Recipe([Source(f"{_HF}/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/{kind}/test/0000.parquet",
                          sha256)], librispeech, megabytes)


RECIPES: Dict[str, Recipe] = {
    "crema-d-full": _cameo("crema_d", 310,
        "e82a079cd43f3405b547e38362ed7b62d498f61b1c7b6e3e299fa7760c39fc0f"),
    "ravdess-full": _cameo("ravdess", 51,
        "8654646ea036ab7f77e50887597067e60766fa5418787dcf9be79ac340cd267a"),
    "tess": Recipe([Source(
        "https://borealisdata.ca/api/access/dataset/:persistentId/?persistentId=doi:10.5683/SP2/E8H2MF&format=original",
        "05acf5f2a333b0c08884b6e9874b90a83b67d866b993afb7e6224c132d2ad5ff")], tess, 224),
    "enterface": _cameo("enterface", 120,
        "2a1baef28ac3ed769a6bda1c45c247451f116135238c291262b8a3d468736334"),
    "jl-corpus": _cameo("jl_corpus", 70,
        "056b93bd66be5ee56b34c888a8f02de24ffd9fa9acf093dc7b1d30e83fb7a11e"),
    "emns": _cameo("emns", 155,
        "67340e4034e4a3e49ba4442b50be1aa71223e4afcd29ef2b8b03dd3245bdb0d2"),
    "emodb": Recipe([Source(
        "https://zenodo.org/api/records/17651657/files/emodb_2.0.zip/content",
        "6a6601666f4c40fefa1285b06ef3e064165f391f5a0ff2271c9849578c14170b")], emodb, 111),
    "pavoque": _cameo("pavoque", 373,
        "f3c5664bc910a44dee106d34393afa6bab5ddab4ad86dcfb34d0c06bac249580"),
    "cafe": _cameo("cafe", 54,
        "cef4c83676038c80841c8b9712be62bbf3d03c8dc148310203b634aad7c4c9e1"),
    "oreau": _cameo("oreau", 19,
        "949ad6d6ec74ce2a95e8cba857dcadc98f374366f3b4a0ad719bf067780734e1"),
    "emozionalmente": _cameo("emozionalmente", 380,
        "37f1f0dc6a85570c893d061fb0bdea7309bfbb34daca78ee39ab288606924c3f"),
    "mesd": _cameo("mesd", 14,
        "9ae09fdb22420e8fc7b32190bb2c7298e1546cd78cea98e4d15086b6d9b8bd0c"),
    "nemo": _cameo("nemo", 210,
        "c6c99380379180ba4f0677966dce434a7823c86742d3fe10995db57b4e525fac"),
    "resd": _cameo("resd", 144,
        "953b888ad4c7b0f7c2168987cf22162621c8fc1292560ba305f47bbb93cc17c3"),
    "subesco": _cameo("subesco", 396,
        "21287e6a8356592edcb5062de936689745f44cd3f8482af90a68b1dee03a756b"),
    "librispeech": _librispeech("clean", 350,
        "7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0"),
    "librispeech-other": _librispeech("other", 333,
        "38e0c86a8104585c577badd707ca4331e20fa2c645f46180af0b7bcdecff9249"),
    "edacc": Recipe([Source(f"{_HF}/edinburghcstr/edacc/resolve/d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66/data/test-{part}.parquet", sha256)
                     for part, sha256 in (
        ("00000-of-00010-f0aceb1ca4406ff1",
         "1aeffcba6a8a77b7b2c0be70fa7a30fa437f8a5705b02d1d5cab2932d76af767"),
        ("00001-of-00010-856b016d9d438ff3",
         "3bbfdd17383d39ffb90f0f28079b9150618312da73f82c4125ad7fbf731d087c"),
        ("00002-of-00010-2b021baedb4deb8a",
         "c165a89a35511863acf301fbca747a92b44a2694a344ebf3edc0586de337ba26"),
        ("00003-of-00010-4de275e704375a02",
         "ca21548f35f7a0c6320ddda70795dd22f5c7ffe5484e381bfb6c0b899dbecde9"),
        ("00004-of-00010-806407c9bc68112a",
         "923dde356508439b93babc65940567d80915ffe34d6fed8dad23e09931388320"),
        ("00005-of-00010-9c97c4c4c8d01f82",
         "5ac07084e88f5acbf3564ed4824bd09cc8bd94f625d0945583317b258f6dc0d4"),
        ("00006-of-00010-cc4648d0f66f65a4",
         "e04f9147c20671e023b9ec52f282e36e3f0702a842a8764c99b9082262c108a2"),
        ("00007-of-00010-ea5ed4464ecff3c9",
         "77a3b90cfe5a07b3037314e382736c50bd79fc50a2e21850978e8f63c7e45f15"),
        ("00008-of-00010-d1aa19b51ad423da",
         "9056bf79642ea7ef6044486b44a2e087cc2b2640bba50dde9f922882d8551598"),
        ("00009-of-00010-648ce5002d124496",
         "4878c2f93d395f3fdc44d8d09e45032c44204f238458a05631e06226531f4a71"),
    )], edacc, 3616),
    "fleurs-ta": _fleurs("ta_in", 407,
        "9ecedf850940ae13b75c1eecee692c581a44b7f560feecd9a53eaf5a3e838be7",
        "244344ef4ca6ee0d9a0a4815686ab633ec2e8d0b70dcb7f63d53033266b99d6e"),
    "fleurs-hi": _fleurs("hi_in", 250,
        "889e82e2875490f9533ff59ab67326fcfa01cf828fc4412758aaaa1f442a729f",
        "47c238b9cf7016ba596639bb3038b0c89dc6e85759f16d09c4f58c6dfa25c65f"),
    "fleurs-ar": _fleurs("ar_eg", 244,
        "af9b9aa3f99c39f90e7f8417f10f2f45a7f783441c6a27abfc2c1bededed4af1",
        "787dc348725c0924ff58c8e379d4ef41a7e488dc2ab2990a0eba4a063856edb1"),
    "fleurs-es": _fleurs("es_419", 583,
        "d107a93a4f54a18ac25cd470bb4cdadce14fb075b0c1d1542258e274d209ec09",
        "981802f6c828fd214fcf8bfc1036d80c9184b6eeb5650b3f7882f8affec046c9"),
    "fleurs-fr": _fleurs("fr_fr", 349,
        "5d06d338b242e00786fcf12c4c92008b9f399d5a5c872c91dca90572e7869c0d",
        "d23690e102f373554d1b544cd2ff1e76e4fedeb04953c0b72751a1b7c518cfdd"),
    "fleurs-de": _fleurs("de_de", 569,
        "82fab72c58a347345675c238f2492bb997105a4ab45d69e2a2b34ed29082fa97",
        "e86b42dfcdef749926cd92135045f87c25966c09e50d01c401adb04ee7d8628f"),
}


# --- Putting them in place ---

def install(name: str) -> int:
    """Builds the dataset next to its place and moves it there when complete."""
    recipe, target = RECIPES[name], DATASETS[name].directory
    DATA_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=DATA_DIR) as work:
        paths = []
        for i, source in enumerate(recipe.sources):
            path = Path(work) / f"download{i}"
            download(source, path)
            found = contents_checksum(path) if name == "tess" else checksum(path)
            if found != source.sha256:
                raise ValueError(f"{source.url} is not the expected file (SHA-256 {found})")
            paths.append(path)

        folder, rows = Path(work) / "dataset", []
        folder.mkdir()
        for filename, audio, about in recipe.clips(*paths):
            if (folder / filename).exists():
                raise ValueError(f"{filename} is there twice")
            info = soundfile.info(io.BytesIO(audio))
            (folder / filename).write_bytes(audio)
            rows.append({"filename": filename, **about, "duration": f"{info.duration:.2f}", "sample_rate": info.samplerate})
        with (folder / DATASETS[name].metadata).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        folder.rename(target)
    return len(rows)


def is_installed(name: str) -> bool:
    return (DATASETS[name].directory / DATASETS[name].metadata).exists()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download datasets into Backend/data")
    parser.add_argument("names", nargs="*", metavar="dataset", help="ids from the list, or 'all'")
    names = parser.parse_args().names
    if not names:
        for name, recipe in RECIPES.items():
            spec = DATASETS[name]
            state = "installed" if is_installed(name) else f"{recipe.megabytes} MB"
            print(f"{name:18} {spec.language:3} {state:>9}  {spec.license:16} {spec.about}")
        return 0
    if "all" in names:
        names = list(RECIPES)
    unknown = [name for name in names if name not in RECIPES]
    if unknown:
        parser.error(f"unknown dataset: {', '.join(unknown)}. Run without arguments for the list.")

    failed = []
    for name in names:
        if is_installed(name):
            print(f"{name}: already there")
            continue
        try:
            print(f"{name}: downloading {RECIPES[name].megabytes} MB ...", flush=True)
            print(f"{name}: {install(name)} clips", flush=True)
        except (OSError, ValueError, KeyError) as e:
            print(f"{name}: failed: {e}", file=sys.stderr)
            failed.append(name)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
