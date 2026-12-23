import logging
import threading
from contextlib import contextmanager
import torch
from transformers import (
    pipeline,
    AutoConfig,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
    WhisperProcessor,
    WhisperForConditionalGeneration,
)
import librosa
import numpy as np
from torch import nn
from transformers.modeling_outputs import SequenceClassifierOutput
from sklearn.decomposition import PCA
from app.core.settings import settings
from sklearn.manifold import TSNE
import umap

logger = logging.getLogger(__name__)


WHISPER_MODEL_IDS = {"base": "openai/whisper-base", "large": "openai/whisper-large-v3"}
_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


class WhisperBundle:
    """
    One loaded Whisper model, shared by transcription, attention, embeddings and saliency.

    Runs with SDPA attention (about twice as fast as eager); calls that need attention
    weights (attention maps, word timestamps) switch to eager for their duration via
    `eager_attention()`. `lock` serialises use of the model across request threads.
    """

    def __init__(self, model_id: str):
        # large-v3 in fp16 on GPU (as before); base stays fp32
        self.dtype = torch.float16 if (torch.cuda.is_available() and "large" in model_id) else torch.float32
        self.lock = threading.RLock()
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, dtype=self.dtype, attn_implementation="sdpa"
        ).to(_DEVICE).eval()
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
    def generate_kwargs(self) -> dict:
        """Language and task for decoding; with no language set, Whisper detects it per clip."""
        kwargs = {"task": "transcribe"}
        if settings.WHISPER_LANGUAGE:
            kwargs["language"] = settings.WHISPER_LANGUAGE
        return kwargs

    def features(self, audio: np.ndarray, sample_rate: int = 16000) -> torch.Tensor:
        """Log-mel input features on the model's device and dtype."""
        feats = self.processor(audio, sampling_rate=sample_rate, return_tensors="pt").input_features
        return feats.to(self.model.device, self.dtype)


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


def _whisper_id(model_size: str) -> str:
    if model_size not in WHISPER_MODEL_IDS:
        raise ValueError(f"Unsupported model size: {model_size}")
    return WHISPER_MODEL_IDS[model_size]


def transcribe_whisper(model_id, audio_file, chunk_length_s=30, batch_size=8) -> str:
    """Transcript of a clip of any length. Word times and attention: see whisper_analysis."""
    audio, _ = librosa.load(audio_file, sr=16000)
    bundle = get_whisper(model_id)
    with bundle.lock:
        result = bundle.pipe(audio.astype(np.float32), return_timestamps=False, chunk_length_s=chunk_length_s,
                             batch_size=batch_size, generate_kwargs=bundle.generate_kwargs)
    return result["text"]


def transcribe_whisper_large(audio_file_path):
    return transcribe_whisper(WHISPER_MODEL_IDS["large"], audio_file_path)


def transcribe_whisper_base(audio_file_path):
    return transcribe_whisper(WHISPER_MODEL_IDS["base"], audio_file_path)


def predict_emotion_wave2vec_with_attention(audio_path):
    """Predict emotion and return attention weights"""
    logger.info(f"predict_emotion_wave2vec_with_attention called: file={audio_path}")
    result = predict_emotion_wave2vec(audio_path, return_attention=True)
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


class Wav2Vec2ForSpeechClassification(Wav2Vec2PreTrainedModel):
    """
    Architecture the emotion checkpoint was trained with: Wav2Vec2 encoder, hidden states
    pooled over time (config.pooling_mode), then Wav2Vec2ClassificationHead.

    The stock Wav2Vec2ForSequenceClassification expects projector/classifier weights this
    checkpoint doesn't have, so loading it that way leaves a randomly initialised head.
    """

    def __init__(self, config):
        super().__init__(config)
        self.pooling_mode = getattr(config, "pooling_mode", "mean")
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = Wav2Vec2ClassificationHead(config)
        self.post_init()

    def _pool(self, hidden_states, attention_mask=None):
        if attention_mask is not None:
            # Average only over frames that correspond to real (non-padded) audio
            frame_mask = self.wav2vec2._get_feature_vector_attention_mask(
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
        outputs = self.wav2vec2(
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


def _load_emotion_model(model_id: str) -> "Wav2Vec2ForSpeechClassification":
    config = AutoConfig.from_pretrained(model_id)
    # The checkpoint config lists Wav2Vec2ForCTC and omits num_labels; take it from id2label.
    config.num_labels = len(config.id2label)
    model = Wav2Vec2ForSpeechClassification.from_pretrained(
        model_id, config=config, attn_implementation="eager"  # eager: attention weights are readable
    )
    model.eval()
    return model


EMOTION_MODEL_ID = "r-f/wav2vec-english-speech-emotion-recognition"


class EmotionBundle:
    """The Wav2Vec2 emotion model, its feature extractor, device, and a lock for request threads."""

    def __init__(self, model_id: str = EMOTION_MODEL_ID):
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
        self.device = _DEVICE
        self.model = _load_emotion_model(model_id).to(self.device)
        self.lock = threading.RLock()

    def inputs(self, audio: np.ndarray, sample_rate: int = 16000):
        """(input_values, attention_mask) on the model's device."""
        inputs = self.feature_extractor(audio, sampling_rate=sample_rate, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device) if "attention_mask" in inputs else None
        return input_values, attention_mask


_emotion_bundle = None
_emotion_lock = threading.Lock()


def get_emotion() -> EmotionBundle:
    """Load the emotion model on first use (not at import) and reuse it."""
    global _emotion_bundle
    if _emotion_bundle is None:
        with _emotion_lock:
            if _emotion_bundle is None:
                logger.info("Loading %s", EMOTION_MODEL_ID)
                _emotion_bundle = EmotionBundle()
    return _emotion_bundle


def preload_models(names) -> None:
    """Load models ahead of the first request. Names: wav2vec2, whisper-base, whisper-large."""
    for name in names:
        if name == "wav2vec2":
            get_emotion()
        elif name.startswith("whisper-"):
            get_whisper(_whisper_id(name.split("-", 1)[1]))
        else:
            logger.warning("Unknown model in PRELOAD_MODELS: %s", name)

_MAX_ATTENTION_HEADS = 16   # heads returned per layer
_MAX_ATTENTION_FRAMES = 100  # frames kept per axis, to bound response size


def predict_emotion_wave2vec(audio_path, return_attention=False):
    """
    Predict emotion with the fine-tuned Wav2Vec2 model.

    With return_attention=True the result also carries the same model's encoder
    self-attention: a list per layer of up to 16 heads, each at most 100x100 frames.
    It is None only if the model returns no attentions; nothing is ever substituted.
    """
    audio, rate = librosa.load(audio_path, sr=16000)
    emo = get_emotion()
    input_values, attention_mask = emo.inputs(audio, rate)

    with emo.lock, torch.no_grad():
        outputs = emo.model(
            input_values=input_values,
            attention_mask=attention_mask,
            output_attentions=return_attention,
        )

    # Calibrated: see EMOTION_TEMPERATURE. The predicted emotion doesn't depend on it.
    probs = torch.nn.functional.softmax(outputs.logits.float() / settings.EMOTION_TEMPERATURE, dim=-1)[0]
    label_idx = int(torch.argmax(probs).item())
    id2label = emo.model.config.id2label if isinstance(emo.model.config.id2label, dict) else {}
    result = {
        "predicted_emotion": id2label.get(label_idx, str(label_idx)),
        "probabilities": {id2label.get(i, f"emotion_{i}"): float(p) for i, p in enumerate(probs.tolist())},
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

def wave2vec(audio_file_path: str, return_probabilities: bool = False):
    """
    Predict emotion using wav2vec2 model.
    
    Args:
        audio_file_path: Path to the audio file
        return_probabilities: If True, returns detailed results with probabilities
    
    Returns:
        If return_probabilities=False: str (emotion label for backward compatibility)
        If return_probabilities=True: dict with prediction and probabilities
    """
    result = predict_emotion_wave2vec(audio_file_path)
    
    if return_probabilities:
        return result
    else:
        # Backward compatibility - return just the emotion string
        return result["predicted_emotion"]


def extract_whisper_embeddings(audio_file_path: str, model_size: str = "base") -> np.ndarray:
    """
    Extract Whisper encoder embeddings from audio file.
    Returns the encoder's hidden states averaged over the clip. Whisper pads its input to 30 s;
    the padding is left out, or the average would mostly measure how short the clip is.
    
    Args:
        audio_file_path: Path to audio file
        model_size: "base" or "large"
    
    Returns:
        numpy array of embeddings (512-dim for base, 1280-dim for large)
    """
    # Load audio
    audio, sample_rate = librosa.load(audio_file_path, sr=16000)
    audio = audio.astype(np.float32)
    
    bundle = get_whisper(_whisper_id(model_size))
    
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

def extract_wav2vec2_embeddings(audio_file_path: str) -> np.ndarray:
    """
    Extract Wav2Vec2 embeddings from audio file.
    Returns pooled hidden states from the last layer.
    
    Args:
        audio_file_path: Path to audio file
    
    Returns:
        numpy array of embeddings
    """
    # Load audio
    audio, rate = librosa.load(audio_file_path, sr=16000)
    
    emo = get_emotion()
    input_values, attention_mask = emo.inputs(audio, rate)
    
    with emo.lock, torch.no_grad():
        # Get hidden states (before classification head)
        outputs = emo.model.wav2vec2(input_values=input_values, attention_mask=attention_mask)
        # outputs.last_hidden_state shape: [batch, time_frames, hidden_size]
        hidden_states = outputs.last_hidden_state
        
        # Mean pooling across time dimension
        pooled_embeddings = torch.mean(hidden_states, dim=1)  # [batch, hidden_size]
        
        # Convert to numpy
        embeddings = pooled_embeddings.cpu().numpy().squeeze()  # [hidden_size]
    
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
