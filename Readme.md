# Hindi ASR Whisper Fine-Tuning and Cleanup Pipeline

AI Researcher Intern Assignment — Josh Talks (Speech & Audio)

## Project Structure

```
├── config.py                  # Centralized configuration
├── main.py                    # CLI runner (python main.py -q [1|2|3|4|all])
├── requirements.txt           # Dependencies
│
├── data/
│   ├── downloader.py          # GCS dataset download + transcription parsing
│   ├── preprocessing.py       # Audio loading, feature extraction, HF Dataset
│
├── models/
│   ├── whisper_model.py       # Whisper loading + inference (Hindi)
│   ├── train.py               # Seq2SeqTrainer fine-tuning with data collator
│   ├── evaluate.py            # FLEURS Hindi evaluation + WER table
│
├── pipeline/
│   ├── number_normalizer.py   # Hindi number words → digits (Q2a)
│   ├── engish_detector.py     # English word detection in Hindi (Q2b)
│
├── analaysis/
│   ├── error_sampling.py      # Stratified error sampling (Q1d)
│   ├── error_tanxonomy.py     # Error taxonomy + fixes (Q1e-g)
│
├── spelling/
│   ├── spell_classifier.py    # Hindi spelling classifier (Q3)
│
├── lattice/
│   ├── lattice_builder.py     # Multi-model alignment lattice (Q4)
│   ├── lattic_wer.py          # Lattice-aware WER computation (Q4)
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run all questions
python main.py -q all

# Run specific question
python main.py -q 2          
python main.py -q 4        

# Q1 with options
python main.py -q 1 --max-samples 100 --skip-train

# Q3 with custom words file
python main.py -q 3 --words-file ./dataset/unique_words.txt
```

## Question Summary

### Q1: Whisper Fine-Tuning
- Downloads Hindi ASR data from GCS
- Preprocesses audio (16kHz, log-mel features)
- Fine-tunes Whisper-small with Seq2SeqTrainer
- Evaluates on FLEURS Hindi test set
- Stratified error sampling (25+ utterances by WER severity)
- Error taxonomy with 7 categories + proposed fixes
- Implements repetition removal fix

### Q2: ASR Cleanup Pipeline
- **Number Normalization**: Full Hindi number system (0–99 + सौ/हज़ार/लाख/करोड़), compound parsing (तीन सौ चौवन → 354), idiom detection (दो-चार stays as-is)
- **English Detection**: 100+ transliteration dictionary, script detection, [EN] tagging

### Q3: Hindi Spelling Classifier
- Multi-strategy: Devanagari structure validation, consonant cluster analysis, English transliteration recognition
- Confidence scoring (high/medium/low) with reasons
- CSV output with word classifications

### Q4: Lattice-Based WER
- Word-level Levenshtein alignment across 5 model outputs
- Lattice bins with spelling/number/phonetic variants
- Model consensus voting (≥3 agree → trust over reference)
- Standard vs Lattice WER comparison table

## Data Access

URLs follow the pattern:
```
https://storage.googleapis.com/upload_goai/{user_id}/{recording_id}_transcription.json
https://storage.googleapis.com/upload_goai/{user_id}/{recording_id}_recording.wav
https://storage.googleapis.com/upload_goai/{user_id}/{recording_id}_metadata.json
```

Place the master `dataset.json` in `./dataset/` directory.