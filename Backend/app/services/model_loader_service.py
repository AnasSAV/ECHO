import logging
import os
import threading
from contextlib import contextmanager
from typing import Callable
import torch
from transformers import (
    pipeline,
    AutoConfig,
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    HubertModel,
    HubertPreTrainedModel,
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
    WhisperProcessor,
    WhisperForConditionalGeneration,
)
import librosa
import numpy as np
from torch import nn
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.models.whisper.tokenization_whisper import LANGUAGES
from sklearn.decomposition import PCA
from app.core.settings import settings
from app.services.languages import language_of
from app.services import own_models, wavlm_emotion
from app.services.model_registry import EMOTION, TRANSCRIPTION, all_models, emotion_name, get_model, own_specs
from sklearn.manifold import TSNE
import umap

logger = logging.getLogger(__name__)


_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
if _DEVICE != "cpu" and "OMP_NUM_THREADS" not in os.environ:
    # The processor only prepares small inputs then. Shared among all cores, the threads mostly wait
    # for each other, which makes everything several times slower as soon as something else runs
    torch.set_num_threads(min(4, torch.get_num_threads()))


def limit_gpu_memory(gigabytes: float) -> None:
    """Let PyTorch use at most this much memory of the GPU. A request that needs more fails with an error."""
    if _DEVICE != "cpu":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, gigabytes * 1024 ** 3 / total))


def give_back_gpu_memory(spare: int = 2 * 1024 ** 3) -> None:
    """PyTorch keeps what a long clip took, up to 20 GB, although others on the computer may need it."""
    if _DEVICE != "cpu" and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > spare:
        torch.cuda.empty_cache()


class WhisperBundle:
    """
    One loaded Whisper model, shared by transcription, attention, embeddings and saliency.

    Runs with SDPA attention (about twice as fast as eager); calls that need attention
    weights (attention maps, word timestamps) switch to eager for their duration via
    `eager_attention()`. `lock` serialises use of the model across request threads.
    """

    def __init__(self, model_id: str):
        """`model_id`: Hugging Face repository, or a folder with its files."""
        self.lock = threading.RLock()
        config = AutoConfig.from_pretrained(model_id)
        if config.model_type != "whisper":
            raise ValueError(f"{model_id} is a {config.model_type} model; only Whisper models can be used for transcription")
        # The large models in fp16 on GPU; the others stay fp32
        self.dtype = torch.float16 if torch.cuda.is_available() and config.d_model >= 1280 else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_id)
        model, report = WhisperForConditionalGeneration.from_pretrained(
            model_id, dtype=self.dtype, attn_implementation="sdpa", output_loading_info=True)
        _refuse_missing(model_id, report)
        _complete_generation_config(model.generation_config, self.processor.tokenizer)
        self.model = model.to(_DEVICE).eval()
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            dtype=self.dtype,
            device=self.model.device,
        )

    @contextmanager
    def eager_attention(self):
        """Eager attention while attention weights are needed. Hold `lock` around it."""
        self.model.set_attn_implementation("eager")
        try:
            yield
        finally:
            self.model.set_attn_implementation("sdpa")

    @property
    def multilingual(self) -> bool:
        """English-only models have no language or task to choose."""
        return bool(getattr(self.model.generation_config, "is_multilingual", True))

    def generate_kwargs(self, language: str) -> dict:
        """Language and task for decoding; with no language, Whisper detects it per clip."""
        if not self.multilingual:
            return {}
        kwargs = {"task": "transcribe"}
        if language:
            kwargs["language"] = language
        return kwargs

    def features(self, audio: np.ndarray, sample_rate: int = 16000) -> torch.Tensor:
        """Log-mel input features on the model's device and dtype."""
        feats = self.processor(audio, sampling_rate=sample_rate, return_tensors="pt").input_features
        return feats.to(self.model.device, self.dtype)


def _refuse_missing(model_id: str, report: dict) -> None:
    """Transformers fills gaps in the weights with random numbers, and the model then answers at random."""
    missing = sorted(name for name in report["missing_keys"] if not name.endswith("masked_spec_embed"))
    if missing:
        raise ValueError(f"{model_id} lacks weights that the model needs: {', '.join(missing[:3])}"
                         f"{f' and {len(missing) - 3} more' if len(missing) > 3 else ''}")


def _complete_generation_config(config, tokenizer) -> None:
    """Many fine-tuned models come without the part that tells Whisper how to ask for a language."""
    if getattr(config, "lang_to_id", None) or getattr(config, "is_multilingual", None) is False:
        return
    ids = {token: tokenizer.convert_tokens_to_ids(token) for token in tokenizer.get_added_vocab()}
    config.is_multilingual = len(tokenizer) >= 51865   # as OpenAI's own code tells them apart
    config.no_timestamps_token_id = ids["<|notimestamps|>"]
    if config.is_multilingual:
        config.lang_to_id = {token: ids[token] for code in LANGUAGES if (token := f"<|{code}|>") in ids}
        config.task_to_id = {task: ids[f"<|{task}|>"] for task in ("transcribe", "translate")}
        config.forced_decoder_ids = None


_whisper_bundles: dict = {}
_whisper_load_locks: dict = {}
_whisper_bundles_lock = threading.Lock()


def get_whisper(model_id: str) -> WhisperBundle:
    """Load each Whisper model once per process and reuse it."""
    bundle = _whisper_bundles.get(model_id)
    if bundle is not None:
        return bundle
    with _whisper_bundles_lock:
        load_lock = _whisper_load_locks.setdefault(model_id, threading.Lock())
    # One lock per model, so loading whisper-large doesn't hold up whisper-base requests
    with load_lock:
        bundle = _whisper_bundles.get(model_id)
        if bundle is None:
            logger.info("Loading %s", model_id)
            bundle = _whisper_bundles[model_id] = WhisperBundle(model_id)
        return bundle


def whisper_for(model: str) -> WhisperBundle:
    """The loaded Whisper model with this id, e.g. "whisper-base"."""
    spec = get_model(model, TRANSCRIPTION)
    return own_models.bundle(model, _own(WhisperBundle)) if model in own_specs else get_whisper(spec.source)


def _own(kind: type) -> Callable:
    """Makes a bundle from the files of a user's model, which are deleted afterwards."""
    def build(folder: str):
        _refuse_oversized(folder)
        bundle = kind(folder)
        if _DEVICE == "cpu":
            # Until they are copied, the weights are read from the file, whose space isn't freed
            for tensor in (*bundle.model.parameters(), *bundle.model.buffers()):
                tensor.data = tensor.data.clone()
        return bundle
    return build


def _refuse_oversized(folder: str) -> None:
    """The size of a model is up to its config.json, which needn't agree with the weights."""
    config = AutoConfig.from_pretrained(folder)
    with torch.device("meta"):
        model = (WhisperForConditionalGeneration if config.model_type == "whisper" else AutoModelForAudioClassification.from_config)(config)
    # Weights take at least two bytes each
    if 2 * sum(p.numel() for p in model.parameters()) > settings.OWN_MODEL_MAX_MB * 1024**2:
        raise ValueError("its config.json describes a larger model than is possible here")


def load_own_model(model: str) -> None:
    if get_model(model).task == TRANSCRIPTION:
        whisper_for(model)
    else:
        get_emotion(model)


def transcribe_audio(model: str, clips: list, language: str, batch_size: int = 8) -> list:
    """Transcripts of 16 kHz clips of any length in one language (empty: detected). Word times and attention: see whisper_analysis."""
    bundle = whisper_for(model)
    with bundle.lock:
        results = bundle.pipe([clip.astype(np.float32) for clip in clips], return_timestamps=False,
                              chunk_length_s=30, batch_size=batch_size, generate_kwargs=bundle.generate_kwargs(language))
    return [result["text"] for result in results]


def transcribe_whisper(model: str, audio_file) -> str:
    return transcribe_audio(model, [librosa.load(audio_file, sr=16000)[0]], language_of(audio_file))[0]


def predict_emotion_wave2vec_with_attention(audio_path, model="wav2vec2"):
    """Predict emotion and return attention weights"""
    logger.info(f"predict_emotion_wave2vec_with_attention called: file={audio_path}")
    result = predict_emotion_wave2vec(audio_path, return_attention=True, model=model)
    logger.info(f"predict_emotion_wave2vec_with_attention result: has_attention={bool(result.get('attention'))}")
    
    # No mock data fallback - return actual results only
    if not result.get('attention'):
        logger.warning("No real attention data extracted from Wav2Vec2 model")
        result['attention'] = None
    
    return result


class Wav2Vec2ClassificationHead(nn.Module):
    """dense -> tanh -> out_proj head, matching the checkpoint's classifier.* weights."""

    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(getattr(config, "final_dropout", 0.0))
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features):
        x = self.dropout(features)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)


class _PooledClassification:
    """
    Architecture the emotion checkpoint was trained with, and many others: an encoder, hidden
    states pooled over time (config.pooling_mode), then Wav2Vec2ClassificationHead.

    The stock Wav2Vec2ForSequenceClassification expects projector/classifier weights this
    checkpoint doesn't have, so loading it that way leaves a randomly initialised head.
    """

    def __init__(self, config):
        super().__init__(config)
        self.pooling_mode = getattr(config, "pooling_mode", "mean")
        setattr(self, self.base_model_prefix, self.encoder_class(config))
        self.classifier = Wav2Vec2ClassificationHead(config)
        self.post_init()

    def _pool(self, hidden_states, attention_mask=None):
        if attention_mask is not None:
            # Average only over frames that correspond to real (non-padded) audio
            frame_mask = self.base_model._get_feature_vector_attention_mask(
                hidden_states.shape[1], attention_mask
            ).unsqueeze(-1).to(hidden_states.dtype)
        else:
            frame_mask = torch.ones_like(hidden_states[..., :1])
        if self.pooling_mode == "max":
            return hidden_states.masked_fill(frame_mask == 0, float("-inf")).max(dim=1).values
        if self.pooling_mode == "sum":
            return (hidden_states * frame_mask).sum(dim=1)
        return (hidden_states * frame_mask).sum(dim=1) / frame_mask.sum(dim=1).clamp(min=1)

    def forward(self, input_values, attention_mask=None, output_attentions=None,
                output_hidden_states=None, return_dict=None, labels=None):
        outputs = self.base_model(
            input_values,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        logits = self.classifier(self._pool(outputs.last_hidden_state, attention_mask))
        return SequenceClassifierOutput(
            logits=logits, hidden_states=outputs.hidden_states, attentions=outputs.attentions
        )


class Wav2Vec2ForSpeechClassification(_PooledClassification, Wav2Vec2PreTrainedModel):
    encoder_class = Wav2Vec2Model


class HubertForSpeechClassification(_PooledClassification, HubertPreTrainedModel):
    encoder_class = HubertModel


_POOLED = {"wav2vec2": Wav2Vec2ForSpeechClassification, "hubert": HubertForSpeechClassification}


def _load_emotion_model(model_id: str) -> "Wav2Vec2ForSpeechClassification":
    config = AutoConfig.from_pretrained(model_id)
    # The checkpoint config lists Wav2Vec2ForCTC and omits num_labels; take it from id2label.
    config.num_labels = len(config.id2label)
    model = Wav2Vec2ForSpeechClassification.from_pretrained(
        model_id, config=config, attn_implementation="eager"  # eager: attention weights are readable
    )
    model.eval()
    return model


def _load_classifier(model_id: str):
    """An emotion model with the classifier of Transformers, or else with that of _PooledClassification."""
    model, report = AutoModelForAudioClassification.from_pretrained(
        model_id, attn_implementation="eager", output_loading_info=True)
    pooled = _POOLED.get(model.config.model_type)
    if pooled and any(name.startswith(("classifier", "projector")) for name in report["missing_keys"]):
        config = AutoConfig.from_pretrained(model_id)
        config.num_labels = len(config.id2label)
        model, report = pooled.from_pretrained(
            model_id, config=config, attn_implementation="eager", output_loading_info=True,
            key_mapping={r"^classifier\.output\.": "classifier.out_proj."})   # another name for the same layer
    _refuse_missing(model_id, report)
    return model.eval()


EMOTION_MODEL_ID = get_model("wav2vec2").source


class EmotionBundle:
    """An emotion model, its feature extractor, device, and a lock for request threads."""

    def __init__(self, model_id: str = EMOTION_MODEL_ID):
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
        self.device = _DEVICE
        if model_id == EMOTION_MODEL_ID:
            model = _load_emotion_model(model_id)
        elif model_id == wavlm_emotion.BASE:
            model = wavlm_emotion.load_wavlm_emotion()
        else:
            model = _load_classifier(model_id)
            encoder = getattr(getattr(model, model.base_model_prefix, None), "encoder", None)
            if not hasattr(encoder, "layers") or getattr(model.config, "id2label", None) is None:
                raise ValueError(f"{model_id} is a {model.config.model_type} model; an emotion model needs "
                                 "a Wav2Vec2-like encoder and class labels")
        rate = getattr(self.feature_extractor, "sampling_rate", 16000)
        if rate != 16000:
            raise ValueError(f"{model_id} listens to audio at {rate} Hz; only 16000 Hz is supported")
        self.model = model.to(self.device)
        # Class names by index, as the rest of the app calls them ("ang" -> "angry")
        self.labels = [emotion_name(str(model.config.id2label[i])) for i in range(len(model.config.id2label))]
        self.lock = threading.RLock()

    @property
    def base(self):
        """The model without its classification head."""
        return getattr(self.model, self.model.base_model_prefix)

    @property
    def layers(self):
        return self.base.encoder.layers

    def embed(self, input_values, attention_mask) -> torch.Tensor:
        """One vector per clip: the average over time of what the classifier is given."""
        weighted = getattr(self.model.config, "use_weighted_layer_sum", False)
        outputs = self.base(input_values=input_values, attention_mask=attention_mask, output_hidden_states=weighted)
        if not weighted:
            return outputs.last_hidden_state.mean(dim=1)
        weights = self.model.layer_weights.softmax(dim=-1)
        return sum(w * layer.mean(dim=1) for w, layer in zip(weights, outputs.hidden_states))

    def inputs(self, audio: np.ndarray, sample_rate: int = 16000):
        """(input_values, attention_mask) on the model's device."""
        inputs = self.feature_extractor(audio, sampling_rate=sample_rate, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device) if "attention_mask" in inputs else None
        return input_values, attention_mask


_emotion_bundles: dict = {}
_emotion_lock = threading.Lock()


def get_emotion(model: str = "wav2vec2") -> EmotionBundle:
    """Load an emotion model on first use (not at import) and reuse it."""
    source = get_model(model, EMOTION).source
    if model in own_specs:
        return own_models.bundle(model, _own(EmotionBundle))
    if source not in _emotion_bundles:
        with _emotion_lock:
            if source not in _emotion_bundles:
                logger.info("Loading %s", source)
                _emotion_bundles[source] = EmotionBundle(source)
    return _emotion_bundles[source]


def preload_models(names) -> None:
    """Load models ahead of the first request, by id: wav2vec2, whisper-base, ..."""
    for name in names:
        spec = all_models().get(name)
        if spec is None:
            logger.warning("Unknown model in PRELOAD_MODELS: %s", name)
        elif spec.task == EMOTION:
            get_emotion(name)
        else:
            whisper_for(name)


_MAX_ATTENTION_HEADS = 16   # heads returned per layer
_MAX_ATTENTION_FRAMES = 100  # frames kept per axis, to bound response size


def temperature_of(model: str) -> float:
    """Divides the scores of an emotion model; 1 for models it isn't known for."""
    known = get_model(model).temperature
    return 1.0 if known is None else settings.EMOTION_TEMPERATURE or known


def predict_emotion_wave2vec(audio_path, return_attention=False, model="wav2vec2"):
    """
    Predict emotion with an emotion model.

    With return_attention=True the result also carries the same model's encoder
    self-attention: a list per layer of up to 16 heads, each at most 100x100 frames.
    It is None only if the model returns no attentions; nothing is ever substituted.
    """
    return predict_emotion_audio(librosa.load(audio_path, sr=16000)[0], return_attention, model)


def predict_emotion_audio(audio: np.ndarray, return_attention=False, model="wav2vec2"):
    """predict_emotion_wave2vec for a 16 kHz clip in memory."""
    emo = get_emotion(model)
    input_values, attention_mask = emo.inputs(audio, 16000)

    with emo.lock, torch.no_grad():
        outputs = emo.model(
            input_values=input_values,
            attention_mask=attention_mask,
            output_attentions=return_attention,
        )

    # The predicted emotion doesn't depend on the temperature
    probs = torch.nn.functional.softmax(outputs.logits.float() / temperature_of(model), dim=-1)[0]
    label_idx = int(torch.argmax(probs).item())
    result = {
        "predicted_emotion": emo.labels[label_idx],
        "probabilities": dict(zip(emo.labels, probs.tolist())),
        "confidence": float(probs[label_idx].item()),
    }

    if return_attention:
        attention_data = None
        if outputs.attentions:
            attention_data = [
                layer[0, :_MAX_ATTENTION_HEADS, :_MAX_ATTENTION_FRAMES, :_MAX_ATTENTION_FRAMES]
                .float().cpu().numpy().tolist()
                for layer in outputs.attentions
                if layer is not None
            ] or None
        if attention_data is None:
            logger.warning("Wav2Vec2 emotion model returned no attention weights")
        result["attention"] = attention_data

    logger.debug("Emotion predicted=%s confidence=%.3f", result["predicted_emotion"], result["confidence"])
    return result

def extract_whisper_embeddings(audio_file_path: str, model: str = "whisper-base") -> np.ndarray:
    """
    Extract Whisper encoder embeddings from audio file.
    Returns the encoder's hidden states averaged over the clip. Whisper pads its input to 30 s;
    the padding is left out, or the average would mostly measure how short the clip is.
    
    Args:
        audio_file_path: Path to audio file
        model: Model id
    
    Returns:
        numpy array of embeddings (512-dim for whisper-base, 1280-dim for whisper-large)
    """
    # Load audio
    audio, sample_rate = librosa.load(audio_file_path, sr=16000)
    audio = audio.astype(np.float32)
    
    bundle = whisper_for(model)
    
    with bundle.lock, torch.no_grad():
        # Log-mel features in the model's dtype (whisper-large runs in fp16 on GPU)
        input_features = bundle.features(audio, sample_rate)
        encoder_outputs = bundle.model.model.encoder(input_features)
        # encoder_outputs.last_hidden_state shape: [batch, time_frames, hidden_size]
        hidden_states = encoder_outputs.last_hidden_state
        
        # One vector per clip, from the frames that hold audio (50 per second)
        n_frames = min(hidden_states.shape[1], max(1, int(np.ceil(len(audio) / sample_rate * 50))))
        pooled_embeddings = torch.mean(hidden_states[:, :n_frames], dim=1)  # [batch, hidden_size]
        
        # Convert to numpy
        embeddings = pooled_embeddings.float().cpu().numpy().squeeze()  # [hidden_size]
    
    return embeddings

def extract_wav2vec2_embeddings(audio_file_path: str, model: str = "wav2vec2") -> np.ndarray:
    """
    Extract an emotion model's embeddings from an audio file: the hidden states its
    classifier uses, averaged over time.
    
    Args:
        audio_file_path: Path to audio file
        model: Model id
    
    Returns:
        numpy array of embeddings
    """
    # Load audio
    audio, rate = librosa.load(audio_file_path, sr=16000)
    
    emo = get_emotion(model)
    input_values, attention_mask = emo.inputs(audio, rate)
    
    with emo.lock, torch.no_grad():
        embeddings = emo.embed(input_values, attention_mask).cpu().numpy().squeeze()  # [hidden_size]
    
    return embeddings

MIN_CLIPS_FOR_LENGTH_REMOVAL = 10


def remove_length(embeddings_list: list, durations: list) -> tuple[list, bool]:
    """
    Embeddings with the part that clip length predicts taken out (least squares over the set,
    on duration and 1/duration), and whether that was done. Whisper's position embeddings make
    length the strongest direction otherwise. Too few clips can't tell length from content.
    """
    t = np.asarray(durations, dtype=float)
    if len(t) < MIN_CLIPS_FOR_LENGTH_REMOVAL or t.min() <= 0 or np.ptp(t) < 1e-3:
        return embeddings_list, False
    X = np.vstack(embeddings_list)
    design = np.column_stack([np.ones_like(t), t, 1 / t])
    fitted = design @ np.linalg.lstsq(design, X, rcond=None)[0]
    return list(X - fitted + X.mean(axis=0)), True


def reduce_dimensions(embeddings_list: list, method: str = "pca", n_components: int = 2) -> np.ndarray:
    """
    Reduce dimensionality of embeddings for visualization.
    
    Args:
        embeddings_list: List of embedding arrays
        method: "pca", "tsne", or "umap"
        n_components: Number of output dimensions (2 or 3)
    
    Returns:
        Reduced embeddings as numpy array [n_samples, n_components]
    """
    if not embeddings_list:
        return np.array([])
    
    # Stack embeddings into matrix
    X = np.vstack(embeddings_list)
    
    if method.lower() == "pca":
        reducer = PCA(n_components=n_components, random_state=42)
    elif method.lower() == "tsne":
        reducer = TSNE(n_components=n_components, random_state=42, perplexity=min(30, len(embeddings_list)-1))
    elif method.lower() == "umap":
        reducer = umap.UMAP(n_components=n_components, random_state=42, n_neighbors=min(15, len(embeddings_list)-1))
    else:
        raise ValueError(f"Unsupported reduction method: {method}")
    
    reduced = reducer.fit_transform(X)
    return reduced


def extract_audio_frequency_features(audio_file_path: str) -> dict:
    """
    Extract comprehensive frequency-domain audio features using librosa.
    
    Args:
        audio_file_path: Path to audio file
    
    Returns:
        Dictionary containing various audio frequency features
    """
    # Load audio with standard sample rate
    audio, sr = librosa.load(audio_file_path, sr=22050)
    
    # Extract various frequency features
    features = {}
    
    # Basic spectral features
    spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, roll_percent=0.85)[0]
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
    zero_crossing_rate = librosa.feature.zero_crossing_rate(audio)[0]
    
    # MFCC features (first 13 coefficients)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    
    # Chroma features (pitch class profiles)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    
    # Tonnetz (tonal centroid features)
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(audio), sr=sr)
    
    # Tempo and beat tracking
    tempo, beats = librosa.beat.beat_track(y=audio, sr=sr)
    
    # RMS Energy
    rms = librosa.feature.rms(y=audio)[0]
    
    # Calculate statistics for each feature
    features = {
        "spectral_centroid": {
            "mean": float(np.mean(spectral_centroids)),
            "std": float(np.std(spectral_centroids)),
            "min": float(np.min(spectral_centroids)),
            "max": float(np.max(spectral_centroids))
        },
        "spectral_rolloff": {
            "mean": float(np.mean(spectral_rolloff)),
            "std": float(np.std(spectral_rolloff)),
            "min": float(np.min(spectral_rolloff)),
            "max": float(np.max(spectral_rolloff))
        },
        "spectral_bandwidth": {
            "mean": float(np.mean(spectral_bandwidth)),
            "std": float(np.std(spectral_bandwidth)),
            "min": float(np.min(spectral_bandwidth)),
            "max": float(np.max(spectral_bandwidth))
        },
        "zero_crossing_rate": {
            "mean": float(np.mean(zero_crossing_rate)),
            "std": float(np.std(zero_crossing_rate)),
            "min": float(np.min(zero_crossing_rate)),
            "max": float(np.max(zero_crossing_rate))
        },
        "rms_energy": {
            "mean": float(np.mean(rms)),
            "std": float(np.std(rms)),
            "min": float(np.min(rms)),
            "max": float(np.max(rms))
        },
        "mfcc": {
            f"mfcc_{i+1}_mean": float(np.mean(mfccs[i])) for i in range(13)
        },
        "chroma": {
            f"chroma_{i+1}_mean": float(np.mean(chroma[i])) for i in range(12)
        },
        "tonnetz": {
            f"tonnetz_{i+1}_mean": float(np.mean(tonnetz[i])) for i in range(6)
        },
        "tempo": float(np.ravel(tempo)[0]),  # librosa returns a one-element array
        "duration": float(len(audio) / sr),
        "sample_rate": int(sr)
    }
    
    # Flatten the nested structure for easier processing
    flattened_features = {}
    for key, value in features.items():
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                flattened_features[f"{key}_{subkey}"] = subvalue
        else:
            flattened_features[key] = value
    
    return flattened_features
