# commit: load whisper model

from transformers import WhisperProcessor, WhisperForConditionalGeneration
from config import MODEL_NAME

def load_model():
    processor = WhisperProcessor.from_pretrained(MODEL_NAME)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    return processor, model