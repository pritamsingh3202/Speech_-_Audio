import os
import unicodedata
import numpy as np
import librosa
import requests
import tempfile
from datasets import Dataset, Audio
from config import SAMPLE_RATE, MAX_INPUT_LENGTH


def load_audio_from_path(path, sr=SAMPLE_RATE):
    """Load audio from local file path."""
    try:
        audio, _ = librosa.load(path, sr=sr)
        return audio
    except Exception as e:
        print(f"[WARN] Failed to load audio {path}: {e}")
        return None


def load_audio_from_url(url, sr=SAMPLE_RATE):
    """Download audio from URL and load."""
    if not url or not url.startswith("http"):
        return None
    
    try:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(response.content)
            tmp_path = f.name
        
        audio, _ = librosa.load(tmp_path, sr=sr)
        os.unlink(tmp_path)
        return audio
    except Exception as e:
        print(f"[WARN] Failed to load audio from URL {url}: {e}")
        return None


def normalize_text(text):
    """
    Normalize Hindi transcription text.
    - Unicode NFC normalization
    - Strip whitespace
    - Remove multiple spaces
    - Keep Devanagari script intact (no lowercasing — Devanagari has no case)
    """
    if not text:
        return ""
    
    # Unicode NFC normalization for consistent Devanagari
    text = unicodedata.normalize("NFC", text)
    
    # Strip and collapse whitespace
    text = " ".join(text.split())
    
    # Remove common punctuation but keep Devanagari purna viram (।)
    import re
    text = re.sub(r'[,;:!?\"\'\(\)\[\]\{\}]', '', text)
    
    return text.strip()


def filter_by_duration(samples, max_duration=MAX_INPUT_LENGTH):
    """Filter out samples longer than max_duration seconds."""
    filtered = [s for s in samples if s.get("duration", 0) <= max_duration or s.get("duration", 0) == 0]
    print(f"[INFO] Kept {len(filtered)} / {len(samples)} samples (max {max_duration}s)")
    return filtered


def preprocess(sample):
    """
    Preprocess a single sample: load audio and normalize text.
    
    Args:
        sample: dict with audio_path/audio_url and text
    
    Returns:
        dict with audio (numpy array) and text (normalized string)
    """
    # Load audio from path or URL
    audio = None
    if sample.get("audio_path") and os.path.exists(sample["audio_path"]):
        audio = load_audio_from_path(sample["audio_path"])
    elif sample.get("audio_url"):
        audio = load_audio_from_url(sample["audio_url"])
    
    if audio is None:
        return None
    
    # Normalize text
    text = normalize_text(sample.get("text", ""))
    
    if not text:
        return None
    
    return {
        "audio": audio,
        "sampling_rate": SAMPLE_RATE,
        "text": text,
    }


def prepare_hf_dataset(samples, processor):
    """
    Convert preprocessed samples into a HuggingFace Dataset
    suitable for Whisper fine-tuning.
    
    Args:
        samples: list of preprocessed sample dicts
        processor: WhisperProcessor instance
    """
    valid_samples = []
    
    for s in samples:
        processed = preprocess(s) if "audio" not in s else s
        if processed is not None:
            valid_samples.append(processed)
    
    if not valid_samples:
        print("[ERROR] No valid samples after preprocessing")
        return None
    
    def prepare_features(batch):
        """Extract features for each batch item."""
        # Extract log-mel features
        audio = batch["audio"]
        input_features = processor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="np"
        ).input_features[0]
        
        # Encode target text
        labels = processor.tokenizer(
            batch["text"],
            truncation=True,
            max_length=448,
            return_tensors="np"
        ).input_ids[0]
        
        return {
            "input_features": input_features,
            "labels": labels,
        }
    
    # Build HuggingFace Dataset
    dataset_dict = {
        "audio": [s["audio"] for s in valid_samples],
        "text": [s["text"] for s in valid_samples],
    }
    
    hf_dataset = Dataset.from_dict(dataset_dict)
    hf_dataset = hf_dataset.map(
        prepare_features,
        remove_columns=["audio", "text"],
        desc="Extracting features"
    )
    
    print(f"[INFO] Prepared dataset with {len(hf_dataset)} samples")
    return hf_dataset