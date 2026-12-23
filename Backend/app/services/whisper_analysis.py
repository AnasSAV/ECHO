"""
What Whisper did with a clip: its transcript, when each word was spoken, and its attention.

Everything comes from one decoder pass over the transcript the app shows, laid out as in
decoding (start tokens, text, end token). Every word therefore knows exactly which decoder
positions belong to it. Only the first 30 seconds are covered: that is Whisper's input window.
"""
from dataclasses import dataclass
from functools import lru_cache

import librosa
import numpy as np
import torch
from scipy.ndimage import median_filter
from transformers.models.whisper.tokenization_whisper import TO_LANGUAGE_CODE, _combine_tokens_into_words

from app.core.settings import settings
from app.services.model_loader_service import WhisperBundle, _whisper_id, get_whisper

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
    self_attention: tuple = ()    # per layer [heads, tokens, tokens]
    cross_attention: tuple = ()   # per layer [heads, tokens, encoder frames]


def load_audio_16k(audio_file) -> np.ndarray:
    return librosa.load(str(audio_file), sr=SAMPLE_RATE)[0].astype(np.float32)


@lru_cache(maxsize=1)
def _code_to_language() -> dict:
    return {code: name for name, code in TO_LANGUAGE_CODE.items()}


def _start_tokens(bundle: WhisperBundle, features: torch.Tensor) -> tuple[list[int], str]:
    """Start tokens Whisper decodes with, and the language they name."""
    tok = bundle.processor.tokenizer
    language = settings.WHISPER_LANGUAGE.lower()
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


def _analyse(bundle: WhisperBundle, audio: np.ndarray, keep_attention: bool) -> WhisperAnalysis:
    tok = bundle.processor.tokenizer
    window = audio[: WINDOW_SECONDS * SAMPLE_RATE]
    duration, analysed = len(audio) / SAMPLE_RATE, len(window) / SAMPLE_RATE
    if not len(window):
        raise ValueError("The audio file is empty")
    features = bundle.features(window, SAMPLE_RATE)

    prefix, language = _start_tokens(bundle, features)
    generated = bundle.model.generate(features, num_beams=BEAMS, max_new_tokens=256,
                                      task="transcribe", language=language)[0].tolist()
    end_token = tok.convert_tokens_to_ids("<|endoftext|>")
    text_ids = [t for t in generated if t < end_token]  # special tokens come after the text ones
    decoder_ids = torch.tensor([prefix + text_ids + [end_token]], device=features.device)
    analysis = WhisperAnalysis(tok.decode(text_ids).strip(), [], decoder_ids, len(prefix), features, duration, analysed)
    if not analysis.text:
        return analysis

    with bundle.eager_attention():
        out = bundle.model(features, decoder_input_ids=decoder_ids, output_attentions=True)
    self_attention = tuple(layer[0].float() for layer in out.decoder_attentions)
    cross_attention = tuple(layer[0].float() for layer in out.cross_attentions)
    if keep_attention:
        analysis.self_attention, analysis.cross_attention = self_attention, cross_attention

    n_frames = max(1, min(cross_attention[0].shape[-1], int(np.ceil(analysed * ENCODER_FPS))))
    starts = _token_starts(cross_attention, bundle.model.generation_config.alignment_heads, len(prefix) - 1, n_frames)
    words, _, token_indices = _combine_tokens_into_words(tok, text_ids, _code_to_language().get(language, "english"))
    for word, indices in zip(words, token_indices):
        if not word.strip():
            continue
        first, last = indices[0], indices[-1] + 1
        analysis.words.append(Word(
            word.strip(), float(min(starts[first], analysed)), float(min(starts[last], analysed)),
            first + len(prefix), last + len(prefix)))
    _trim_silence(analysis.words, window)
    return analysis


def analyse_whisper(audio_file, model_size: str = "base", keep_attention: bool = True) -> WhisperAnalysis:
    bundle = get_whisper(_whisper_id(model_size))
    audio = load_audio_16k(audio_file)
    with bundle.lock, torch.no_grad():
        return _analyse(bundle, audio, keep_attention)


def word_chunks(analysis: WhisperAnalysis) -> list[dict]:
    return [{"text": w.text, "timestamp": [w.start, w.end]} for w in analysis.words]


def attention_pairs(audio_file, model_size: str, layer: int, head: int) -> dict:
    """
    Attention of one decoder head, per word and over time.

    Word to word: the share of a word's attention that goes to each word (summed over the
    target word's tokens, averaged over the attending word's own). The decoder reads left to
    right, so a word attends only to itself and earlier words; the rest goes to the start tokens.
    Timeline: where in the audio the same head listens while producing the transcript.
    """
    config = get_whisper(_whisper_id(model_size)).model.config
    if not 0 <= layer < config.decoder_layers or not 0 <= head < config.decoder_attention_heads:
        raise ValueError(f"whisper-{model_size} has layers 0-{config.decoder_layers - 1} "
                         f"and heads 0-{config.decoder_attention_heads - 1}")
    analysis = analyse_whisper(audio_file, model_size)
    if not analysis.words:
        raise NoSpeechError("Whisper found no speech in this clip")

    weights = analysis.self_attention[layer][head].cpu().numpy()
    words = analysis.words
    pairs, start_token_attention = [], []
    for i, source in enumerate(words):
        row = weights[source.first:source.last].mean(axis=0)
        start_token_attention.append(float(row[: analysis.prefix_length].sum()))
        for j, target in enumerate(words[: i + 1]):
            pairs.append({
                "from_word": source.text, "to_word": target.text,
                "from_time": [source.start, source.end], "to_time": [target.start, target.end],
                "attention_weight": float(row[target.first:target.last].sum()),
                "from_index": i, "to_index": j,
            })

    # Position p of the decoder produces token p + 1
    p = analysis.prefix_length
    listening = analysis.cross_attention[layer][head][p - 1:-2].mean(dim=0).cpu().numpy()
    step = int(TIMELINE_STEP * ENCODER_FPS)
    n_frames = min(len(listening), int(np.ceil(analysis.analysed_duration * ENCODER_FPS)))
    timeline = [{"time": i / ENCODER_FPS, "attention": float(listening[i:min(i + step, n_frames)].sum())}
                for i in range(0, n_frames, step)]
    return {
        "model": f"whisper-{model_size}",
        "layer": layer,
        "head": head,
        "text": analysis.text,
        "attention_pairs": pairs,
        "start_token_attention": start_token_attention,
        "timestamp_attention": timeline,
        # The input is padded to 30 s, and some heads mostly look at the padding
        "attention_in_clip": float(listening[:n_frames].sum()),
        "total_duration": analysis.duration,
        "analysed_duration": analysis.analysed_duration,
        "sequence_length": int(analysis.decoder_ids.shape[1]),
        "word_chunks": word_chunks(analysis),
    }


def transcribe_with_attention(audio_file, model_size: str = "base") -> dict:
    """Transcript, word times, and decoder self-attention per layer: [heads, tokens, tokens]."""
    analysis = analyse_whisper(audio_file, model_size)
    tokens = get_whisper(_whisper_id(model_size)).processor.tokenizer.convert_ids_to_tokens(
        analysis.decoder_ids[0].tolist())
    return {
        "text": analysis.text,
        "chunks": word_chunks(analysis),
        "tokens": tokens,
        "attention": [layer.cpu().numpy().tolist() for layer in analysis.self_attention] or None,
    }
