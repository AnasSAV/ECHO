"""
Explanations and metrics say what they claim to: words get their own attention and time,
saliency finds the audio the output depends on, noise is relative to the clip, error rates agree.
"""
import csv
import dataclasses
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from app.api import common
from app.api.routes import attention, saliency
from app.core.settings import settings
from app.services import dataset_service, metrics, saliency_service as sal, whisper_analysis as wa
from app.services import model_loader_service as mls
from app.services import predictions
from app.services import pertubation_service as ps

DATA = Path(__file__).resolve().parents[1] / "data"
CV = DATA / "common_voice_valid_dev"
SR = 16000


def cv_clips(n):
    clips = sorted(CV.glob("*.mp3"))[:n]
    if not clips:
        pytest.skip("Common Voice subset not present")
    return clips


@pytest.fixture
def silent_wav(tmp_path):
    path = tmp_path / "silent.wav"
    sf.write(path, np.zeros(SR), SR)
    return path


# --- Transcript metrics ---------------------------------------------------------------

@pytest.mark.parametrize("predicted, reference, wer", [
    ("Hello there, world!", "hello there world", 0),
    ("I don't have 20 dogs, Mr. O'Neil.", "i do not have twenty dogs mister o'neil", 0),
    ("hello world", "hello there world", 1 / 3),
    ("", "hi there", 1),
    ("red green blue white black", "pink", 5),
])
def test_word_error_rate(predicted, reference, wer):
    m = metrics.transcript_metrics(predicted, reference)
    assert m["word_error_rate"] == pytest.approx(wer)
    assert m["accuracy_percentage"] == pytest.approx(max(0, 1 - wer) * 100)


def test_metrics_are_absent_without_reference_words():
    m = metrics.transcript_metrics("hello", "?!")
    assert m["word_error_rate"] is None and m["accuracy_percentage"] is None


def test_normalisation_of_other_languages_keeps_their_words(monkeypatch):
    monkeypatch.setattr(settings, "WHISPER_LANGUAGE", "fr")
    assert metrics.normalise("Où est-il, déjà ?") == "où est il déjà"


# --- Noise ----------------------------------------------------------------------------

@pytest.mark.parametrize("level", [0.5, 0.005])
@pytest.mark.parametrize("snr", [0, 10, 30])
def test_noise_is_relative_to_the_clip(level, snr):
    clean = level * torch.sin(torch.arange(SR) * 0.2)[None]
    noisy = ps.add_noise_at_snr(clean, snr)
    scale = (noisy * clean).sum() / (clean * clean).sum()  # undo a possible reduction in level
    noise = noisy / scale - clean
    assert 10 * torch.log10(clean.pow(2).mean() / noise.pow(2).mean()) == pytest.approx(snr, abs=0.3)
    assert noisy.abs().max() <= 1


async def test_failed_perturbation_is_an_error_and_leaves_no_file(client, uploads_dir_unchanged, silent_upload):
    r = await client.post("/perturb", json={
        "file_path": f"uploads/{silent_upload.name}",
        "perturbations": [{"type": "noise", "params": {"snr_db": 10}},
                          {"type": "time_masking", "params": {}}]})
    assert r.status_code == 422
    assert "silent" in r.json()["detail"]


@pytest.fixture
def silent_upload():
    path = Path(settings.UPLOAD_DIR) / "accuracy-test-silent.wav"
    sf.write(path, np.zeros(SR), SR)
    yield path
    path.unlink(missing_ok=True)


@pytest.fixture
def uploads_dir_unchanged(silent_upload):
    before = set(Path(settings.UPLOAD_DIR).iterdir())
    yield
    assert set(Path(settings.UPLOAD_DIR).iterdir()) == before


# --- Emotion --------------------------------------------------------------------------

@pytest.mark.parametrize("label, known, correct", [
    ("fearful", True, True), ("happy", True, False), ("calm", False, None),
])
async def test_ravdess_labels_are_compared_in_the_models_terms(client, tmp_path, monkeypatch, label, known, correct):
    folder = tmp_path / "ravdess_subset"
    folder.mkdir()
    (folder / "b.wav").write_bytes(label.encode())
    (folder / "ravdess_subset_metadata.csv").write_text(f"filename,emotion\nb.wav,{label}\n")
    monkeypatch.setitem(dataset_service.DATASET_PATHS, "ravdess", folder / "ravdess_subset_metadata.csv")
    monkeypatch.setitem(dataset_service.DATASET_BASE_DIRS, "ravdess", folder)
    monkeypatch.setitem(predictions.MODEL_FUNCTIONS, "wav2vec2", lambda path: {
        "predicted_emotion": "fear", "probabilities": {"fear": 0.6, "happy": 0.4}, "confidence": 0.6})
    for _ in range(2):  # computed, then cached
        body = (await client.post("/inferences/wav2vec2-detailed", json={
            "dataset": "ravdess", "dataset_file": "b.wav", "include_attention": False})).json()
        assert body["ground_truth_emotion"] == label
        assert (body["ground_truth_known_to_model"], body["is_correct"]) == (known, correct)
        assert body["dataset_in_training"] is True


async def test_failed_emotion_prediction_is_an_error(client, tmp_path, monkeypatch):
    (tmp_path / "x.wav").write_bytes(b"failing clip")
    monkeypatch.setattr(common, "resolve_file", lambda dataset, name, sid=None: tmp_path / name)

    def fail(path):
        raise RuntimeError("model broke")

    monkeypatch.setitem(predictions.MODEL_FUNCTIONS, "wav2vec2", fail)
    r = await client.post("/inferences/wav2vec2-detailed", json={
        "dataset": "common-voice", "dataset_file": "x.wav", "include_attention": False})
    assert r.status_code == 500 and "model broke" in r.json()["detail"]


@pytest.mark.models
def test_temperature_lowers_confidence_but_keeps_the_prediction(speechlike_wav, monkeypatch):
    calibrated = mls.predict_emotion_wave2vec(str(speechlike_wav))
    monkeypatch.setattr(settings, "EMOTION_TEMPERATURE", 1.0)
    raw = mls.predict_emotion_wave2vec(str(speechlike_wav))
    assert calibrated["predicted_emotion"] == raw["predicted_emotion"]
    assert calibrated["confidence"] < raw["confidence"]
    assert sum(calibrated["probabilities"].values()) == pytest.approx(1)


# --- Embeddings -----------------------------------------------------------------------

def test_clip_length_is_removed_from_embeddings():
    rng = np.random.default_rng(0)
    t = rng.uniform(1, 10, 40)
    content = rng.normal(size=(40, 8))
    X = content + np.outer(t, rng.normal(size=8)) * 3
    adjusted, removed = mls.remove_length(list(X), list(t))
    assert removed
    points = mls.reduce_dimensions(adjusted, "pca", 2)
    assert max(abs(np.corrcoef(points[:, i], t)[0, 1]) for i in (0, 1)) < 0.01


def test_length_is_kept_when_there_are_too_few_clips():
    X = [np.ones(4), np.zeros(4), np.ones(4) * 2]
    assert mls.remove_length(X, [1, 2, 3]) == (X, False)


@pytest.mark.models
def test_whisper_embedding_ignores_padding(speechlike_wav):
    bundle = mls.whisper_for("whisper-base")
    audio = wa.load_audio_16k(speechlike_wav)
    with torch.no_grad():
        hidden = bundle.model.model.encoder(bundle.features(audio)).last_hidden_state[0]
    n = int(np.ceil(len(audio) / SR * 50))
    expected = hidden[:n].mean(dim=0).cpu().numpy()
    np.testing.assert_allclose(mls.extract_whisper_embeddings(str(speechlike_wav), "whisper-base"), expected, atol=1e-4)


# --- Word times and attention ---------------------------------------------------------

@pytest.mark.models
def test_analysis_matches_the_transcript_and_covers_it_in_order():
    for clip in cv_clips(6):
        a = wa.analyse_whisper(clip)
        assert a.text == mls.transcribe_whisper("whisper-base", str(clip)).strip()
        assert " ".join(w.text for w in a.words).split() == a.text.split()
        assert all(0 <= w.start <= w.end <= a.duration + 1e-6 for w in a.words)
        assert all(w.end <= nxt.start + 1e-6 for w, nxt in zip(a.words, a.words[1:]))


@pytest.mark.models
def test_analysis_detects_the_language_when_none_is_set(monkeypatch):
    monkeypatch.setattr(settings, "WHISPER_LANGUAGE", "")
    clip = cv_clips(3)[2]
    a = wa.analyse_whisper(clip)
    tok = mls.whisper_for("whisper-base").processor.tokenizer
    assert tok.convert_ids_to_tokens(a.decoder_ids[0, :4].tolist()) == [
        "<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"]
    assert a.text == mls.transcribe_whisper("whisper-base", str(clip)).strip()


@pytest.mark.models
def test_word_times_follow_the_audio(tmp_path):
    """The same clip after two seconds of silence: every word moves by two seconds."""
    clip = cv_clips(2)[1]
    audio = wa.load_audio_16k(clip)
    shifted = tmp_path / "shifted.wav"
    sf.write(shifted, np.concatenate([np.zeros(2 * SR), audio]), SR)
    a, b = wa.analyse_whisper(clip), wa.analyse_whisper(shifted)
    assert a.text == b.text
    assert np.median([y.start - x.start for x, y in zip(a.words, b.words)]) == pytest.approx(2, abs=0.15)


@pytest.mark.models
def test_each_word_has_all_of_its_own_attention():
    clip = cv_clips(3)[2]
    result = wa.attention_pairs(clip, "whisper-base", 2, 1)
    n = len(result["word_chunks"])
    assert len(result["attention_pairs"]) == n * (n + 1) // 2  # itself and earlier words only
    totals = np.array(result["start_token_attention"])
    for pair in result["attention_pairs"]:
        totals[pair["from_index"]] += pair["attention_weight"]
    np.testing.assert_allclose(totals, 1, atol=1e-3)  # nothing lost or assigned to the wrong word
    assert result["timestamp_attention"][-1]["time"] <= result["total_duration"]
    assert result["attention_in_clip"] == pytest.approx(sum(p["attention"] for p in result["timestamp_attention"]))


@pytest.mark.models
def test_words_of_several_tokens_use_their_own_rows():
    for clip in cv_clips(12):
        a = wa.analyse_whisper(clip)
        i = next((i for i, w in enumerate(a.words) if w.last - w.first > 1), None)
        if i is None:
            continue
        w = a.words[i]
        tok = mls.whisper_for("whisper-base").processor.tokenizer
        assert tok.decode(a.decoder_ids[0, w.first:w.last].tolist()).strip() == w.text
        pair = next(p for p in wa.attention_pairs(clip, "whisper-base", 1, 0)["attention_pairs"]
                    if p["from_index"] == p["to_index"] == i)
        block = a.self_attention[1][0][w.first:w.last, w.first:w.last].sum(dim=1).mean()
        assert pair["attention_weight"] == pytest.approx(float(block), abs=1e-4)
        return
    pytest.fail("expected a word of several tokens in the sample")


@pytest.mark.models
def test_other_heads_methods_and_words_do_not_transcribe_again(monkeypatch):
    clip = str(cv_clips(3)[2])
    first = wa.attention_pairs(clip, "whisper-base", 0, 0)

    def fail(*args, **kwargs):
        raise AssertionError("the clip was transcribed again")

    monkeypatch.setattr(wa, "_analyse", fail)
    assert wa.attention_pairs(clip, "whisper-base", 5, 7)["attention_pairs"] != first["attention_pairs"]
    assert sal.generate_saliency(clip, "whisper-base", "gradient", 1)["words"] == first["word_chunks"]


async def test_attention_errors_are_errors(client, tmp_path, monkeypatch):
    (tmp_path / "a.wav").write_bytes(b"attention clip")
    monkeypatch.setattr(common, "resolve_file", lambda dataset, name, sid=None: tmp_path / name)
    body = {"model": "whisper-base", "dataset": "common-voice", "dataset_file": "a.wav"}

    def fail_with(error):
        def fail(*args):
            raise error
        monkeypatch.setattr(attention, "attention_pairs", fail)

    for error, status in [(wa.NoSpeechError("no speech"), 422), (ValueError("no such layer"), 400),
                          (RuntimeError("broke"), 500)]:
        fail_with(error)
        r = await client.post("/inferences/attention-pairs", json=body)
        assert r.status_code == status and str(error) in r.json()["detail"]
    assert (await client.post("/inferences/attention-pairs", json={**body, "model": "wav2vec2"})).status_code == 400


# --- Saliency -------------------------------------------------------------------------

def _toy(method):
    """A model that only listens to 0.5-0.75 s of a one-second clip."""
    layer = torch.nn.Identity()
    torch.manual_seed(0)
    x = torch.randn(1, 4, 100) + 2

    def score(batch):
        hidden = layer(batch.transpose(1, 2) * 1.0)  # [batch, frames, channels]
        return hidden[:, 50:75].sum(dim=(1, 2))

    segments = [(i / 4, (i + 1) / 4, f"w{i}") for i in range(4)]
    return sal._run(sal.Explained(x, torch.zeros_like(x), score, layer, 100, 100, 1.0, segments), method)


@pytest.mark.parametrize("method", ["gradient", "ig", "shap", "lime"])
def test_methods_find_the_only_part_that_matters(method):
    result = _toy(method)
    intensity = [s["intensity"] for s in result["segments"]]
    assert intensity[2] == 1
    assert max(intensity[:2] + intensity[3:]) < 0.1  # and no artificial minimum for the rest
    series = np.array(result["series"])
    assert series[26:36].min() > 0.2 and series[:20].max() < 0.1
    assert _toy(method) == result  # the same every time


def test_negative_contributions_are_not_shown_as_important():
    x = torch.ones(1, 100)
    weights = torch.cat([torch.full((50,), 1.0), torch.full((50,), -3.0)])
    explained = sal.Explained(x, torch.zeros_like(x), lambda b: (b * weights).sum(1), None, 100, 100, 1.0,
                              [(0, 0.5, "for"), (0.5, 1, "against")])
    first, second = sal._run(explained, "ig")["segments"]
    assert first["intensity"] == 1 and second["intensity"] == 0
    assert second["saliency"] == pytest.approx(-150, rel=1e-3)


async def test_saliency_rejects_methods_that_do_not_suit_the_model(client):
    for body in ({"model": "whisper-base", "method": "gradcam"}, {"model": "wav2vec2", "method": "gradient"},
                 {"model": "wav2vec2", "word_index": 0}):
        r = await client.post("/saliency/generate", json={**body, "dataset": "common-voice", "dataset_file": "a.mp3"})
        assert r.status_code == 400, body


async def test_saliency_failures_are_errors(client, tmp_path, monkeypatch):
    (tmp_path / "a.wav").write_bytes(b"saliency clip")
    monkeypatch.setattr(common, "resolve_file", lambda dataset, name, sid=None: tmp_path / name)

    def fail(*args):
        raise wa.NoSpeechError("no speech")

    monkeypatch.setattr(saliency, "generate_saliency", fail)
    r = await client.post("/saliency/generate", json={
        "model": "whisper-base", "dataset": "common-voice", "dataset_file": "a.wav"})
    assert r.status_code == 422


@pytest.mark.models
def test_silence_has_nothing_to_explain(silent_wav, monkeypatch):
    real = sal.recent_analysis

    def without_words(*args, **kwargs):
        return dataclasses.replace(real(*args, **kwargs), words=[])

    monkeypatch.setattr(sal, "recent_analysis", without_words)
    with pytest.raises(wa.NoSpeechError):
        sal.generate_saliency(str(silent_wav), "whisper-base")


def _drop(explained, segments, k):
    """How much the score falls when the k segments ranked highest are silenced."""
    order = sorted(range(len(segments)), key=lambda i: -segments[i]["saliency"])[:k]
    changed = explained.inputs.clone()
    for i in order:
        a, b = (int(segments[i][t] * explained.fps) for t in ("start_time", "end_time"))
        changed[..., a:b] = explained.baseline[..., a:b]
    with torch.no_grad():
        return float(explained.score(explained.inputs) - explained.score(changed))


def _random_drop(explained, segments, k, tries=8):
    rng = np.random.default_rng(0)
    return np.mean([_drop(explained, [{**s, "saliency": v} for s, v in zip(segments, rng.random(len(segments)))], k)
                    for _ in range(tries)])


@pytest.mark.models
@pytest.mark.parametrize("method", sal.WHISPER_METHODS)
def test_whisper_saliency_passes_a_deletion_test(method):
    bundle = mls.whisper_for("whisper-base")
    top, random = [], []
    for clip in cv_clips(24)[::3]:
        with torch.no_grad():
            analysis = wa._analyse(bundle, wa.load_audio_16k(clip), "en", False)
        if not analysis.words:
            continue
        x = sal._whisper_explained(bundle, analysis, None)
        edges = np.linspace(0, x.duration, 33)
        x.segments = [(a, b, None) for a, b in zip(edges, edges[1:])]
        segments = sal._run(x, method)["segments"]
        top.append(_drop(x, segments, 8))
        random.append(_random_drop(x, segments, 8))
    assert np.mean(top) > 1.4 * np.mean(random)


@pytest.mark.models
def test_explaining_one_word_points_at_that_word():
    """Where the word was said must matter more for it than for the transcript's other words."""
    hits = total = 0
    for clip in cv_clips(3):
        n = len(wa.analyse_whisper(clip).words)
        for i in range(n):
            segments = sal.generate_saliency(str(clip), "whisper-base", "lime", i)["segments"]
            best = max(range(n), key=lambda j: segments[j]["saliency"])
            hits += abs(best - i) <= 1
            total += 1
    assert hits / total > 0.6, f"{hits} of {total}"


@pytest.mark.models
def test_long_clips_say_how_much_was_analysed(tmp_path):
    path = tmp_path / "long.wav"
    sf.write(path, 0.1 * np.sin(np.arange(20 * SR) * 0.05), SR)
    result = sal.generate_saliency(str(path), "wav2vec2")
    assert result["total_duration"] == pytest.approx(20)
    assert result["analysed_duration"] == pytest.approx(settings.MAX_SALIENCY_SECONDS)
    assert result["segments"][-1]["end_time"] == pytest.approx(settings.MAX_SALIENCY_SECONDS)


def test_common_voice_error_rate_is_measured_like_whispers_own():
    """Reference texts survive normalisation (they would silently count as wrong otherwise)."""
    path = CV / "common_voice_valid_data_metadata.csv"
    if not path.exists():
        pytest.skip("Common Voice subset not present")
    with open(path) as f:
        texts = [row["text"] for row in csv.DictReader(f)]
    assert all(metrics.transcript_metrics(t, t)["word_error_rate"] == 0 for t in texts)
