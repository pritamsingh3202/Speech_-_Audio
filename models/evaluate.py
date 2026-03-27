# models/evaluate.py — WER evaluation on FLEURS Hindi test set

import torch
import numpy as np
from jiwer import wer
from datasets import load_dataset
from tqdm import tqdm
from config import FLEURS_DATASET, FLEURS_LANG, SAMPLE_RATE, OUTPUT_DIR


def load_fleurs_test():
    """
    Load the Hindi portion of the FLEURS test dataset.

    Returns:
        HuggingFace Dataset with audio and transcription columns
    """
    print("[INFO] Loading FLEURS Hindi test set...")
    dataset = load_dataset(FLEURS_DATASET, FLEURS_LANG, split="test", trust_remote_code=True)
    print(f"[INFO] FLEURS test set: {len(dataset)} samples")
    return dataset


def run_inference(dataset, processor, model, device=None):
    """
    Run Whisper inference on a dataset.

    Args:
        dataset: HuggingFace Dataset with 'audio' column
        processor: WhisperProcessor
        model: WhisperForConditionalGeneration
        device: torch device

    Returns:
        list of (reference, prediction) tuples
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    results = []

    for sample in tqdm(dataset, desc="Running inference"):
        audio = sample["audio"]["array"]
        reference = sample["transcription"]

        # Extract features
        input_features = processor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt"
        ).input_features.to(device)

        # Generate
        with torch.no_grad():
            predicted_ids = model.generate(
                input_features,
                max_new_tokens=400,
            )

        prediction = processor.batch_decode(
            predicted_ids, skip_special_tokens=True
        )[0].strip()

        results.append({
            "reference": reference,
            "prediction": prediction,
        })

    return results


def compute_wer(results):
    """
    Compute Word Error Rate from a list of result dicts.

    Args:
        results: list of dicts with 'reference' and 'prediction' keys

    Returns:
        WER score (float)
    """
    refs = [r["reference"] for r in results]
    preds = [r["prediction"] for r in results]
    return wer(refs, preds)


def evaluate(refs=None, preds=None, results=None):
    """
    Compute and print WER.

    Can accept either:
        - refs and preds as separate lists
        - results as list of dicts with 'reference' and 'prediction'

    Returns:
        WER score
    """
    if results is not None:
        refs = [r["reference"] for r in results]
        preds = [r["prediction"] for r in results]

    score = wer(refs, preds)
    print(f"\n{'='*50}")
    print(f"  Word Error Rate (WER): {score:.4f} ({score*100:.2f}%)")
    print(f"  Evaluated on {len(refs)} samples")
    print(f"{'='*50}\n")
    return score


def evaluate_both_models(processor, pretrained_model, finetuned_model, device=None):
    """
    Evaluate both pretrained and fine-tuned Whisper on FLEURS Hindi.
    Reports WER in a structured table.

    Args:
        processor: WhisperProcessor
        pretrained_model: original Whisper-small model
        finetuned_model: fine-tuned model
        device: torch device

    Returns:
        dict with WER scores for both models
    """
    fleurs = load_fleurs_test()

    print("\n[1/2] Evaluating pretrained Whisper-small...")
    pretrained_results = run_inference(fleurs, processor, pretrained_model, device)
    pretrained_wer = compute_wer(pretrained_results)

    print("\n[2/2] Evaluating fine-tuned Whisper-small...")
    finetuned_results = run_inference(fleurs, processor, finetuned_model, device)
    finetuned_wer = compute_wer(finetuned_results)

    # Print structured table
    print("\n" + "=" * 60)
    print(f"{'Model':<35} {'WER':>10} {'WER %':>10}")
    print("-" * 60)
    print(f"{'Whisper-small (pretrained)':<35} {pretrained_wer:>10.4f} {pretrained_wer*100:>9.2f}%")
    print(f"{'Whisper-small (fine-tuned Hindi)':<35} {finetuned_wer:>10.4f} {finetuned_wer*100:>9.2f}%")
    print(f"{'Improvement':<35} {(pretrained_wer - finetuned_wer):>10.4f} {(pretrained_wer - finetuned_wer)*100:>9.2f}%")
    print("=" * 60 + "\n")

    return {
        "pretrained_wer": pretrained_wer,
        "finetuned_wer": finetuned_wer,
        "pretrained_results": pretrained_results,
        "finetuned_results": finetuned_results,
    }