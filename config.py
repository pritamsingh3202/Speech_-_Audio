# config.py — Centralized configuration for Hindi ASR Pipeline

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
AUDIO_DIR = os.path.join(DATA_DIR, "audio")
TRANSCRIPTION_DIR = os.path.join(DATA_DIR, "transcriptions")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ─── Dataset 
DATASET_JSON = os.path.join(DATA_DIR, "dataset.json")
GCS_BASE_URL = "https://storage.googleapis.com/upload_goai"

# ─── Model 
MODEL_NAME = "openai/whisper-small"
LANGUAGE = "hi"
TASK = "transcribe"
SAMPLE_RATE = 16000

# ─── Training Hyperparameters
TRAIN_BATCH_SIZE = 8
EVAL_BATCH_SIZE = 4
LEARNING_RATE = 1e-5
NUM_EPOCHS = 3
WARMUP_STEPS = 500
GRADIENT_ACCUMULATION_STEPS = 2
FP16 = False
SAVE_STEPS = 500
EVAL_STEPS = 500
LOGGING_STEPS = 100
MAX_INPUT_LENGTH = 30  # seconds

# ─── FLEURS Dataset for evaluation
FLEURS_DATASET = "google/fleurs"
FLEURS_LANG = "hi_in"

# ─── Spelling 
WORDS_FILE = os.path.join(DATA_DIR, "unique_words.txt")
SPELLING_OUTPUT = os.path.join(RESULTS_DIR, "spelling_results.csv")

# Create directories
for d in [DATA_DIR, AUDIO_DIR, TRANSCRIPTION_DIR, OUTPUT_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)