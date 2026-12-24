import logging
import torch
import uuid
import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from .dataset_service import resolve_file
from .languages import copy_suffix
from app.core.security import resolve_upload_path

logger = logging.getLogger(__name__)

MAX_SHIFT_SEMITONES = 6
MAX_EFFECT_SECONDS = 30  # pitch shift / time stretch input cap, keeps requests bounded
MAX_STRETCH = 4


def load_audio(path) -> Tuple[torch.Tensor, int]:
    """Load audio as a float32 tensor [channels, time] without torchaudio/FFmpeg."""
    try:
        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)  # [time, channels]
        return torch.from_numpy(np.ascontiguousarray(data.T)), sample_rate
    except Exception:
        # Formats libsndfile can't decode (e.g. .m4a) go through librosa/audioread
        data, sample_rate = librosa.load(str(path), sr=None, mono=False)
        data = np.atleast_2d(data).astype(np.float32)
        return torch.from_numpy(data), int(sample_rate)


def save_wav(path, waveform: torch.Tensor, sample_rate: int) -> None:
    """Write a [channels, time] tensor as 16-bit PCM WAV, clipping to [-1, 1]."""
    audio = waveform.detach().cpu().clamp(-1.0, 1.0).numpy().T  # [time, channels]
    sf.write(str(path), audio, sample_rate, subtype="PCM_16", format="WAV")

DEFAULT_SNR_DB = 20


def add_noise_at_snr(waveform, snr_db: float, generator: Optional[torch.Generator] = None):
    """
    Add white noise `snr_db` decibels quieter than the clip (0 = equally loud), so the same
    setting is equally hard on quiet and loud recordings.
    waveform: Tensor [channels, time]
    """
    power = waveform.pow(2).mean()
    if power <= 1e-10:
        raise ValueError("The clip is silent, so noise can't be set relative to it")
    noise = torch.randn(waveform.shape, generator=generator, dtype=waveform.dtype)
    noisy = waveform + noise * torch.sqrt(power / 10 ** (float(snr_db) / 10) / noise.pow(2).mean())
    # Turn the result down instead of clipping it, which would change the noise level
    peak = noisy.abs().max()
    return noisy / peak if peak > 1 else noisy


def add_gaussian_noise(waveform, noise_level=0.005):
    """Add noise of a fixed standard deviation, whatever the clip's loudness."""
    return waveform + torch.randn_like(waveform) * noise_level

def apply_time_masking(waveform, mask_start_percent, mask_end_percent):
    """
    Apply time masking to a portion of the waveform
    waveform: Tensor [channels, time]
    mask_start_percent: Start percentage (0-100)
    mask_end_percent: End percentage (0-100)
    """
    channels, length = waveform.shape
    start_idx = int(length * mask_start_percent / 100)
    end_idx = int(length * mask_end_percent / 100)
    
    # Create a copy to avoid modifying original
    masked_waveform = waveform.clone()
    masked_waveform[:, start_idx:end_idx] = 0
    
    return masked_waveform

def apply_frequency_masking(waveform, sample_rate, mask_freq_start, mask_freq_end):
    """
    Apply frequency masking to the waveform
    waveform: Tensor [channels, time]
    sample_rate: Sample rate of the audio
    mask_freq_start: Start frequency in Hz
    mask_freq_end: End frequency in Hz
    """
    # Real FFT: one bin per non-negative frequency, so zeroing a bin removes it entirely
    # (a complex FFT would also need the mirrored negative-frequency bins zeroed)
    n = waveform.shape[-1]
    spectrum = torch.fft.rfft(waveform, dim=-1)
    freqs = torch.fft.rfftfreq(n, 1 / sample_rate)
    freq_mask = (freqs >= mask_freq_start) & (freqs <= mask_freq_end)
    spectrum[:, freq_mask] = 0
    return torch.fft.irfft(spectrum, n=n, dim=-1)

def _per_channel(waveform, effect) -> torch.Tensor:
    """Run a librosa effect on each channel; lengths are trimmed to the shortest."""
    outputs = [effect(channel.numpy()) for channel in waveform]
    length = min(len(o) for o in outputs)
    return torch.from_numpy(np.stack([o[:length] for o in outputs]).astype(np.float32))


def apply_pitch_shift(waveform, sample_rate, pitch_shift_semitones):
    """
    Shift pitch by a number of semitones (clamped to +/-6), keeping duration.
    waveform: Tensor [channels, time]. Errors propagate so the caller reports them.
    """
    n_steps = max(-MAX_SHIFT_SEMITONES, min(MAX_SHIFT_SEMITONES, float(pitch_shift_semitones)))
    if abs(n_steps) < 0.1:
        return waveform
    waveform = waveform[..., : sample_rate * MAX_EFFECT_SECONDS]
    return _per_channel(waveform, lambda y: librosa.effects.pitch_shift(y=y, sr=sample_rate, n_steps=n_steps))


def apply_time_stretch(waveform, stretch_factor, sample_rate=None):
    """
    Change duration without changing pitch. stretch_factor is the new duration as a
    fraction of the original, matching the UI: 0.5 = half as long (2x faster),
    2.0 = twice as long (2x slower). librosa's rate is the inverse (rate > 1 = faster).
    waveform: Tensor [channels, time]. Errors propagate so the caller reports them.
    """
    factor = float(stretch_factor)
    if factor <= 0:
        raise ValueError("stretch_factor must be positive")
    if not 1 / MAX_STRETCH <= factor <= MAX_STRETCH:
        raise ValueError(f"stretch_factor must be between {1 / MAX_STRETCH:g} and {MAX_STRETCH}")
    if abs(factor - 1.0) < 0.01:
        return waveform
    rate = 1.0 / factor
    if sample_rate:
        waveform = waveform[..., : sample_rate * MAX_EFFECT_SECONDS]
    return _per_channel(waveform, lambda y: librosa.effects.time_stretch(y=y, rate=rate))

def apply_perturbations(waveform, sample_rate, perturbations: List[Dict[str, Any]]) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """
    Apply multiple perturbations to a waveform
    waveform: Tensor [channels, time]
    sample_rate: Sample rate of the audio
    perturbations: List of perturbation dictionaries
    Returns: (perturbed_waveform, applied_perturbations)
    """
    perturbed_waveform = waveform.clone()
    applied_perturbations = []
    
    for perturbation in perturbations:
        perturbation_type = perturbation.get("type")
        params = perturbation.get("params", {})
        
        try:
            if perturbation_type == "noise":
                if "noise_level" in params and "snr_db" not in params:
                    noise_params = {"noise_level": params["noise_level"]}
                    perturbed_waveform = add_gaussian_noise(perturbed_waveform, noise_params["noise_level"])
                else:
                    noise_params = {"snr_db": params.get("snr_db", DEFAULT_SNR_DB)}
                    perturbed_waveform = add_noise_at_snr(perturbed_waveform, noise_params["snr_db"])
                applied_perturbations.append({
                    "type": "noise",
                    "params": noise_params,
                    "status": "applied"
                })
                
            elif perturbation_type == "time_masking":
                mask_start = params.get("mask_start_percent", 20)
                mask_end = params.get("mask_end_percent", 40)
                perturbed_waveform = apply_time_masking(perturbed_waveform, mask_start, mask_end)
                applied_perturbations.append({
                    "type": "time_masking",
                    "params": {"mask_start_percent": mask_start, "mask_end_percent": mask_end},
                    "status": "applied"
                })
                
            elif perturbation_type == "frequency_masking":
                mask_freq_start = params.get("mask_freq_start", 1000)
                mask_freq_end = params.get("mask_freq_end", 2000)
                perturbed_waveform = apply_frequency_masking(perturbed_waveform, sample_rate, mask_freq_start, mask_freq_end)
                applied_perturbations.append({
                    "type": "frequency_masking",
                    "params": {"mask_freq_start": mask_freq_start, "mask_freq_end": mask_freq_end},
                    "status": "applied"
                })
                
            elif perturbation_type == "pitch_shift":
                pitch_shift_semitones = params.get("pitch_shift_semitones", 2)
                perturbed_waveform = apply_pitch_shift(perturbed_waveform, sample_rate, pitch_shift_semitones)
                applied_perturbations.append({
                    "type": "pitch_shift",
                    "params": {"pitch_shift_semitones": pitch_shift_semitones},
                    "status": "applied"
                })
                
            elif perturbation_type == "time_stretch":
                stretch_factor = params.get("stretch_factor", 1.1)
                perturbed_waveform = apply_time_stretch(perturbed_waveform, stretch_factor, sample_rate)
                applied_perturbations.append({
                    "type": "time_stretch",
                    "params": {"stretch_factor": stretch_factor},
                    "status": "applied"
                })
                
            else:
                applied_perturbations.append({
                    "type": perturbation_type,
                    "params": params,
                    "status": "unsupported"
                })
                
        except Exception as e:
            applied_perturbations.append({
                "type": perturbation_type,
                "params": params,
                "status": "failed",
                "error": str(e)
            })
    
    return perturbed_waveform, applied_perturbations

def perturb_and_save(file_path: str, perturbations: List[Dict[str, Any]], output_dir: str = "uploads", dataset: str = None, session_id: str = None) -> Dict[str, Any]:
    """
    Apply perturbations to an audio file and save the result
    file_path: Path to the input audio file (can be dataset path or absolute path)
    perturbations: List of perturbation dictionaries
    output_dir: Directory to save the perturbed audio
    dataset: Dataset name if file_path is a dataset file
    session_id: Session ID for custom dataset resolution
    Returns: Dictionary with file info and metadata
    """
    # Resolve the file path - handle both dataset files and uploaded files
    try:
        if dataset:
            # Dataset file: resolved by name inside that dataset (built-in or own custom)
            resolved_path = resolve_file(dataset, file_path, session_id)
        else:
            # Uploaded file: must sit directly inside uploads/
            resolved_path = resolve_upload_path(file_path)
    except (FileNotFoundError, ValueError) as e:
        return {
            "original_file": file_path,
            "perturbed_file": "",
            "filename": "",
            "duration_ms": 0,
            "sample_rate": 0,
            "applied_perturbations": [],
            "success": False,
            "error": str(e)
        }
    
    # Load the audio file
    try:
        waveform, sample_rate = load_audio(resolved_path)
    except Exception as e:
        return {
            "original_file": file_path,
            "perturbed_file": "",
            "filename": "",
            "duration_ms": 0,
            "sample_rate": 0,
            "applied_perturbations": [],
            "success": False,
            "error": f"Failed to load audio file: {str(e)}"
        }
    
    # Apply perturbations
    perturbed_waveform, applied_perturbations = apply_perturbations(waveform, sample_rate, perturbations)
    failed = [p for p in applied_perturbations if p["status"] != "applied"]
    if failed:
        # A copy with only some of the changes would be compared as if it had all of them
        return {
            "original_file": file_path,
            "perturbed_file": "",
            "filename": "",
            "duration_ms": 0,
            "sample_rate": sample_rate,
            "applied_perturbations": applied_perturbations,
            "success": False,
            "error": "; ".join(f"{p['type']}: {p.get('error', p['status'])}" for p in failed)
        }
    
    # Generate output filename
    # Always WAV: lossless and writable for every input format
    output_filename = f"{resolved_path.stem}_perturbed_{uuid.uuid4().hex[:8]}{copy_suffix(resolved_path)}"
    output_path = Path(output_dir) / output_filename
    
    # Ensure output directory exists
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save the perturbed audio
    save_wav(output_path, perturbed_waveform, sample_rate)
    
    # Calculate duration
    duration_ms = int(perturbed_waveform.shape[-1] / sample_rate * 1000)
    
    # Use forward slashes for web compatibility
    perturbed_file_path = str(output_path).replace("\\", "/")
    
    return {
        "original_file": file_path,
        "perturbed_file": perturbed_file_path,
        "filename": output_filename,
        "duration_ms": duration_ms,
        "sample_rate": sample_rate,
        "applied_perturbations": applied_perturbations,
        "success": True
    }