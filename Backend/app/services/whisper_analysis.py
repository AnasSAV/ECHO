"""
What Whisper did with a clip: its transcript, when each word was spoken, and its attention.

Everything comes from one decoder pass over the transcript the app shows, laid out as in
decoding (start tokens, text, end token). Every word therefore knows exactly which decoder
positions belong to it. Only the first 30 seconds are covered: that is Whisper's input window.
"""
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import torch
from scipy.ndimage import median_filter
from transformers.models.whisper.tokenization_whisper import TO_LANGUAGE_CODE, _combine_tokens_into_words

from app.core.cache_keys import file_fingerprint
from app.services.languages import language_of
from app.services.model_loader_service import WhisperBundle, whisper_for

SAMPLE_RATE = 16000
WINDOW_SECONDS = 30
ENCODER_FPS = 50        # encoder output frames per second
BEAMS = 5               # the ASR pipeline's default, so both give the same transcript
TIMELINE_STEP = 0.1     # seconds per point of the attention timeline


class NoSpeechError(ValueError):
    """Whisper found no words in the clip, so there is nothing to explain."""


@dataclass
class Word:
    text: str
    start: float
    end: float
    first: int  # position of the word's first token in the decoder input
    last: int   # position after its last token


@dataclass
class WhisperAnalysis:
    text: str
    words: list[Word]
    decoder_ids: torch.Tensor     # [1, tokens]: start tokens, text, end token
    prefix_length: int            # number of start tokens
    features: torch.Tensor        # log-mel input
    duration: float               # whole clip, in seconds
    analysed_duration: float      # part inside Whisper's window
    language: str                 # that it was transcribed in, as a code
    self_attention: tuple = ()    # per layer [heads, tokens, tokens]
    cross_attention: tuple = ()   # per layer [heads, tokens, encoder frames]
    word_attention: "np.ndarray | None" = None  # [layers, heads, words, 1 + words]; column 0: start tokens
    listening: "np.ndarray | None" = None       # [layers, heads, timeline steps]


def load_audio_16k(audio_file) -> np.ndarray:
    return librosa.load(str(audio_file), sr=SAMPLE_RATE)[0].astype(np.float32)


@lru_cache(maxsize=1)
def _code_to_language() -> dict:
    return {code: name for name, code in TO_LANGUAGE_CODE.items()}


def _start_tokens(bundle: WhisperBundle, features: torch.Tensor, language: str) -> tuple[list[int], str]:
    """Start tokens Whisper decodes with, and the language they name. No language: it is detected."""
    tok = bundle.processor.tokenizer
    if not bundle.multilingual:
        return [tok.convert_tokens_to_ids("<|startoftranscript|>"), tok.convert_tokens_to_ids("<|notimestamps|>")], "en"
    language = language.lower()
    language = TO_LANGUAGE_CODE.get(language, language)
    if language:
        language_id = tok.convert_tokens_to_ids(f"<|{language}|>")
    else:
        language_id = int(bundle.model.detect_language(features)[0])
        language = tok.convert_ids_to_tokens(language_id).strip("<|>")
    ids = [tok.convert_tokens_to_ids("<|startoftranscript|>"), language_id,
           tok.convert_tokens_to_ids("<|transcribe|>"), tok.convert_tokens_to_ids("<|notimestamps|>")]
    return ids, language


def _token_starts(cross_attention, alignment_heads, first_row: int, n_frames: int) -> np.ndarray:
    """
    Start time of each token, by dynamic time warping over the attention of the heads that
    follow the audio (the method OpenAI's implementation uses for word timestamps).
    Row `first_row` is the decoder position that produces the first text token.
    """
    maps = torch.stack([cross_attention[layer][head] for layer, head in alignment_heads])
    maps = maps[:, :, :n_frames].float()
    maps = maps / maps.sum(-1, keepdim=True).clamp(min=1e-9)  # attention within the clip only
    maps = median_filter(maps.cpu().numpy(), size=(1, 1, 7))
    std = maps.std(axis=1, keepdims=True)
    maps = (maps - maps.mean(axis=1, keepdims=True)) / np.where(std > 0, std, 1)
    _, path = librosa.sequence.dtw(C=-maps.mean(axis=0)[first_row:-1], step_sizes_sigma=np.array([[1, 1], [1, 0], [0, 1]]))
    path = path[::-1]
    tokens, frames = path[:, 0], path[:, 1]
    starts = np.concatenate([[True], np.diff(tokens) > 0])
    return frames[starts] / ENCODER_FPS


def _trim_silence(words: list[Word], audio: np.ndarray) -> None:
    """The alignment counts silence around the speech as part of the first and last words; cut it off."""
    if not words:
        return
    _, (start, end) = librosa.effects.trim(audio, top_db=35)
    words[0].start = max(words[0].start, min(start / SAMPLE_RATE, words[0].end - 0.1))
    words[-1].end = min(words[-1].end, max(end / SAMPLE_RATE, words[-1].start + 0.1))


def _summarise_attention(analysis: WhisperAnalysis, self_attention: tuple, cross_attention: tuple) -> None:
    """Attention of every layer and head per word and over time, small enough to keep in memory."""
    if not analysis.words:
        return
    device = self_attention[0].device
    n_tokens, p = analysis.decoder_ids.shape[1], analysis.prefix_length
    # rows average over the attending word's tokens, columns add up the attended word's tokens
    rows = torch.zeros(len(analysis.words), n_tokens, device=device)
    columns = torch.zeros(n_tokens, len(analysis.words) + 1, device=device)
    columns[:p, 0] = 1
    for i, word in enumerate(analysis.words):
        rows[i, word.first:word.last] = 1 / (word.last - word.first)
        columns[word.first:word.last, i + 1] = 1
    analysis.word_attention = torch.stack([rows @ layer @ columns for layer in self_attention]).cpu().numpy()

    step = int(TIMELINE_STEP * ENCODER_FPS)
    n_frames = min(cross_attention[0].shape[-1], int(np.ceil(analysis.analysed_duration * ENCODER_FPS)))
    # Position p of the decoder produces token p + 1
    listening = torch.stack([layer[:, p - 1:-2, :n_frames].mean(dim=1) for layer in cross_attention])
    listening = torch.nn.functional.pad(listening, (0, -n_frames % step))
    analysis.listening = listening.unflatten(-1, (-1, step)).sum(-1).cpu().numpy()


def generate(bundle: WhisperBundle, features: torch.Tensor, language: str) -> list[int]:
    """Token ids of the transcript of log-mel features, decoded as the ASR pipeline does."""
    options = {"task": "transcribe", "language": language} if bundle.multilingual else {}
    return bundle.model.generate(features, num_beams=BEAMS, max_new_tokens=256, **options)[0].tolist()


def _alignment_heads(bundle: WhisperBundle) -> list:
    """Heads known to follow the audio; without a list, all heads of the decoder's second half (as OpenAI does)."""
    heads = getattr(bundle.model.generation_config, "alignment_heads", None)
    if heads:
        return heads
    config = bundle.model.config
    return [[layer, head] for layer in range(config.decoder_layers // 2, config.decoder_layers)
            for head in range(config.decoder_attention_heads)]


def _analyse(bundle: WhisperBundle, audio: np.ndarray, language: str, keep_attention: bool) -> WhisperAnalysis:
    tok = bundle.processor.tokenizer
    window = audio[: WINDOW_SECONDS * SAMPLE_RATE]
    duration, analysed = len(audio) / SAMPLE_RATE, len(window) / SAMPLE_RATE
    if not len(window):
        raise ValueError("The audio file is empty")
    features = bundle.features(window, SAMPLE_RATE)

    prefix, language = _start_tokens(bundle, features, language)
    generated = generate(bundle, features, language)
    end_token = tok.convert_tokens_to_ids("<|endoftext|>")
    text_ids = [t for t in generated if t < end_token]  # special tokens come after the text ones
    decoder_ids = torch.tensor([prefix + text_ids + [end_token]], device=features.device)
    analysis = WhisperAnalysis(tok.decode(text_ids).strip(), [], decoder_ids, len(prefix), features, duration, analysed, language)
    if not analysis.text:
        return analysis

    with bundle.eager_attention():
        out = bundle.model(features, decoder_input_ids=decoder_ids, output_attentions=True)
    self_attention = tuple(layer[0].float() for layer in out.decoder_attentions)
    cross_attention = tuple(layer[0].float() for layer in out.cross_attentions)
    if keep_attention:
        analysis.self_attention, analysis.cross_attention = self_attention, cross_attention

    n_frames = max(1, min(cross_attention[0].shape[-1], int(np.ceil(analysed * ENCODER_FPS))))
    starts = _token_starts(cross_attention, _alignment_heads(bundle), len(prefix) - 1, n_frames)
    words, _, token_indices = _combine_tokens_into_words(tok, text_ids, _code_to_language().get(language, "english"))
    for word, indices in zip(words, token_indices):
        if not word.strip():
            continue
        first, last = indices[0], indices[-1] + 1
        analysis.words.append(Word(
            word.strip(), float(min(starts[first], analysed)), float(min(starts[last], analysed)),
            first + len(prefix), last + len(prefix)))
    _trim_silence(analysis.words, window)
    _summarise_attention(analysis, self_attention, cross_attention)
    return analysis


def analyse_whisper(audio_file, model: str = "whisper-base", keep_attention: bool = True) -> WhisperAnalysis:
    bundle = whisper_for(model)
    audio = load_audio_16k(audio_file)
    with bundle.lock, torch.no_grad():
        return _analyse(bundle, audio, language_of(audio_file), keep_attention)


_RECENT_CLIPS = 32
_recent: "OrderedDict[tuple, WhisperAnalysis]" = OrderedDict()
_recent_lock = threading.Lock()


def forget_recent(model: str) -> None:
    with _recent_lock:
        for key in [key for key in _recent if key[0] == model]:
            del _recent[key]


def recent_analysis(audio_file, model: str = "whisper-base") -> WhisperAnalysis:
    """
    Analysis of a clip, kept for the clips looked at last: another attention head, saliency
    method or word then doesn't run the transcription again. Without the raw attention.
    """
    key = (model, file_fingerprint(Path(audio_file)), language_of(audio_file))
    with _recent_lock:
        if key in _recent:
            _recent.move_to_end(key)
            return _recent[key]
    analysis = analyse_whisper(audio_file, model, keep_attention=False)
    with _recent_lock:
        _recent[key] = analysis
        while len(_recent) > _RECENT_CLIPS:
            _recent.popitem(last=False)
    return analysis


def word_chunks(analysis: WhisperAnalysis) -> list[dict]:
    return [{"text": w.text, "timestamp": [w.start, w.end]} for w in analysis.words]


def attention_pairs(audio_file, model: str, layer: Optional[int], head: int) -> dict:
    """
    Attention of one decoder head, per word and over time.

    Word to word: the share of a word's attention that goes to each word (summed over the
    target word's tokens, averaged over the attending word's own). The decoder reads left to
    right, so a word attends only to itself and earlier words; the rest goes to the start tokens.
    Timeline: where in the audio the same head listens while producing the transcript.
    Without a layer it is the middle one, which usually shows the clearest patterns.
    """
    config = whisper_for(model).model.config
    layer = config.decoder_layers // 2 if layer is None else layer
    if not 0 <= layer < config.decoder_layers or not 0 <= head < config.decoder_attention_heads:
        raise ValueError(f"{model} has layers 0-{config.decoder_layers - 1} "
                         f"and heads 0-{config.decoder_attention_heads - 1}")
    analysis = recent_analysis(audio_file, model)
    if not analysis.words:
        raise NoSpeechError("Whisper found no speech in this clip")

    words = analysis.words
    weights = analysis.word_attention[layer, head]
    listening = analysis.listening[layer, head]
    pairs = [{
        "from_word": source.text, "to_word": target.text,
        "from_time": [source.start, source.end], "to_time": [target.start, target.end],
        "attention_weight": float(weights[i, j + 1]),
        "from_index": i, "to_index": j,
    } for i, source in enumerate(words) for j, target in enumerate(words[: i + 1])]
    return {
        "model": model,
        "layer": layer,
        "head": head,
        "layers": config.decoder_layers,
        "heads": config.decoder_attention_heads,
        "text": analysis.text,
        "attention_pairs": pairs,
        "start_token_attention": weights[:, 0].tolist(),
        "timestamp_attention": [{"time": round(i * TIMELINE_STEP, 3), "attention": float(value)}
                                for i, value in enumerate(listening)],
        # The input is padded to 30 s, and some heads mostly look at the padding
        "attention_in_clip": float(listening.sum()),
        "total_duration": analysis.duration,
        "analysed_duration": analysis.analysed_duration,
        "sequence_length": int(analysis.decoder_ids.shape[1]),
        "word_chunks": word_chunks(analysis),
    }


def transcribe_with_attention(audio_file, model: str = "whisper-base") -> dict:
    """Transcript, word times, and decoder self-attention per layer: [heads, tokens, tokens]."""
    analysis = analyse_whisper(audio_file, model)
    tokens = whisper_for(model).processor.tokenizer.convert_ids_to_tokens(
        analysis.decoder_ids[0].tolist())
    return {
        "text": analysis.text,
        "chunks": word_chunks(analysis),
        "tokens": tokens,
        "attention": [layer.cpu().numpy().tolist() for layer in analysis.self_attention] or None,
    }
