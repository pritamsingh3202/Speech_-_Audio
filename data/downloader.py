import os
import json
import requests
from tqdm import tqdm
from config import GCS_BASE_URL, AUDIO_DIR, TRANSCRIPTION_DIR, DATASET_JSON


def fetch_json(url):
    """Fetch JSON from a URL with error handling."""
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"[WARN] Failed to fetch {url}: {e}")
        return None


def build_url(user_id, recording_id, suffix):
    """
    Build GCS URL from user_id, recording_id, and suffix.
    Example: https://storage.googleapis.com/upload_goai/967179/825780_transcription.json
    """
    return f"{GCS_BASE_URL}/{user_id}/{recording_id}_{suffix}"


def extract_text_from_transcription(data):
    """
    Extract full text from transcription JSON.
    Format: list of {start, end, speaker_id, text} segments.
    Returns concatenated text from all segments.
    """
    if isinstance(data, list):
        texts = [seg.get("text", "").strip() for seg in data if seg.get("text")]
        return " ".join(texts)
    
    if isinstance(data, dict):
        return data.get("text") or data.get("transcription") or ""
    
    return ""


def download_audio(url, save_path):
    """Download audio file from URL."""
    if os.path.exists(save_path):
        return save_path
    
    try:
        resp = requests.get(url, timeout=120, stream=True)
        resp.raise_for_status()
        with open(save_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        return save_path
    except Exception as e:
        print(f"[WARN] Failed to download audio {url}: {e}")
        return None


def load_dataset_manifest(json_path=None):
    """
    Load the master dataset JSON file.
    Expected format: list of dicts with keys:
      user_id, recording_id, language, duration,
      rec_url_gcp, transcription_url, metadata_url
    """
    path = json_path or DATASET_JSON
    if not os.path.exists(path):
        print(f"[INFO] Dataset manifest not found at {path}")
        return []
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    return data if isinstance(data, list) else [data]


def download_sample(sample):
    """
    Download a single sample's audio and transcription.
    
    Args:
        sample: dict with keys rec_url_gcp, transcription_url,
                and optionally user_id, recording_id
    
    Returns:
        dict with audio_path, text, duration, user_id, recording_id
    """
    # Get transcription
    trans_url = sample.get("transcription_url", "")
    
    if trans_url.startswith("http"):
        trans_data = fetch_json(trans_url)
        text = extract_text_from_transcription(trans_data) if trans_data else ""
    else:
        text = sample.get("text", "")
    
    # Get audio
    audio_url = sample.get("rec_url_gcp", "")
    audio_path = None
    
    if audio_url.startswith("http"):
        rec_id = sample.get("recording_id", "unknown")
        user_id = sample.get("user_id", "unknown")
        filename = f"{user_id}_{rec_id}.wav"
        save_path = os.path.join(AUDIO_DIR, filename)
        audio_path = download_audio(audio_url, save_path)
    
    return {
        "audio_path": audio_path,
        "audio_url": audio_url,
        "text": text,
        "duration": sample.get("duration", 0),
        "user_id": sample.get("user_id"),
        "recording_id": sample.get("recording_id"),
    }


def download_all(manifest=None, max_samples=None):
    """
    Download the full dataset.
    
    Args:
        manifest: list of sample dicts, or None to load from DATASET_JSON
        max_samples: optional limit on number of samples to download
    
    Returns:
        list of downloaded sample dicts
    """
    if manifest is None:
        manifest = load_dataset_manifest()
    
    if not manifest:
        print("[WARN] No manifest data. Using sample URL for demo.")
        manifest = [{
            "user_id": 967179,
            "recording_id": 825780,
            "rec_url_gcp": build_url(967179, 825780, "audio.wav"),
            "transcription_url": build_url(967179, 825780, "transcription.json"),
            "duration": 0,
            "language": "hi"
        }]
    
    if max_samples:
        manifest = manifest[:max_samples]
    
    downloaded = []
    for sample in tqdm(manifest, desc="Downloading dataset"):
        result = download_sample(sample)
        if result["text"]:  # Only keep samples with transcription
            downloaded.append(result)
    
    print(f"[INFO] Downloaded {len(downloaded)} / {len(manifest)} samples")
    return downloaded