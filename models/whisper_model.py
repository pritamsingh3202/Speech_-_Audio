# models/whisper_model.py — Whisper model loading and inference

import torch
import numpy as np
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from config import MODEL_NAME, LANGUAGE, TASK, SAMPLE_RATE


def load_model(model_name=None, device=None):
    """
    Load Whisper model and processor.
    
    Args:
        model_name: model identifier (default: config.MODEL_NAME)
        device: torch device (auto-detected if None)
    
    Returns:
        (processor, model, device)
    """
    model_name = model_name or MODEL_NAME
    
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"[INFO] Loading {model_name} on {device}")
    
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model = model.to(device)
    
    # Set forced decoder IDs for Hindi transcription
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=LANGUAGE, task=TASK
    )
    model.config.suppress_tokens = []
    
    return processor, model, device


def transcribe(audio, processor, model, device=None):
    """
    Transcribe a single audio array using Whisper.
    
    Args:
        audio: numpy array of audio samples at 16kHz
        processor: WhisperProcessor
        model: WhisperForConditionalGeneration
        device: torch device
    
    Returns:
        transcribed text string
    """
    if device is None:
        device = next(model.parameters()).device
    
    # Prepare input features
    input_features = processor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt"
    ).input_features.to(device)  
  
    with torch.no_grad():
        predicted_ids = model.generate(
            input_features,
            max_new_tokens=448,
            language=LANGUAGE,
            task=TASK,
        )
    
    # Decode
    transcription = processor.batch_decode(
        predicted_ids, skip_special_tokens=True
    )[0]
    
    return transcription.strip()


def transcribe_batch(audio_list, processor, model, device=None, batch_size=8):
    """
    Transcribe a batch of audio arrays.
    
    Args:
        audio_list: list of numpy arrays
        processor: WhisperProcessor
        model: WhisperForConditionalGeneration
        device: torch device
        batch_size: processing batch size
    
    Returns:
        list of transcribed text strings
    """
    if device is None:
        device = next(model.parameters()).device
    
    results = []
    
    for i in range(0, len(audio_list), batch_size):
        batch = audio_list[i:i + batch_size]
        
        input_features = processor(
            batch,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        ).input_features.to(device)
        
        with torch.no_grad():
            predicted_ids = model.generate(
                input_features,
                max_new_tokens=448,
                language=LANGUAGE,
                task=TASK,
            )
        
        transcriptions = processor.batch_decode(
            predicted_ids, skip_special_tokens=True
        )
        results.extend([t.strip() for t in transcriptions])
    
    return results
