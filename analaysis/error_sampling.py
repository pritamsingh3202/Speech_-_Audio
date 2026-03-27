# analaysis/error_sampling.py — Systematic error sampling for Q1(d)
# Samples 25+ utterances using stratified + systematic approaches

import json
import os
from jiwer import wer as compute_wer_single
from config import RESULTS_DIR


def compute_per_utterance_wer(results):
    """
    Compute per-utterance WER for each result.

    Args:
        results: list of dicts with 'reference' and 'prediction'

    Returns:
        list of dicts with added 'wer' field
    """
    for r in results:
        try:
            r["wer"] = compute_wer_single(r["reference"], r["prediction"])
        except Exception:
            r["wer"] = 1.0  # Treat failures as 100% error
    return results


def sample_errors(results, min_samples=25, strategy="stratified"):
    """
    Systematically sample utterances where the model produces errors.

    Strategy: Stratified by WER severity buckets + systematic (every Nth).

    Severity Buckets:
        - Low error:    0 < WER <= 0.25
        - Medium error: 0.25 < WER <= 0.50
        - High error:   0.50 < WER <= 0.75
        - Critical:     WER > 0.75

    Args:
        results: list of dicts with 'reference', 'prediction', 'wer'
        min_samples: minimum number of samples to return
        strategy: "stratified" or "systematic"

    Returns:
        list of sampled error dicts with sampling metadata
    """
    # Filter only errors (WER > 0)
    errors = [r for r in results if r.get("wer", 0) > 0]

    if not errors:
        print("[INFO] No errors found!")
        return []

    if strategy == "systematic":
        # Every Nth error
        step = max(1, len(errors) // min_samples)
        sampled = errors[::step]
        for s in sampled:
            s["sampling_method"] = f"systematic_every_{step}th"
        return sampled[:min_samples]

    # Stratified sampling by WER severity
    buckets = {
        "low_error (0-25%)": [r for r in errors if r["wer"] <= 0.25],
        "medium_error (25-50%)": [r for r in errors if 0.25 < r["wer"] <= 0.50],
        "high_error (50-75%)": [r for r in errors if 0.50 < r["wer"] <= 0.75],
        "critical (75-100%)": [r for r in errors if r["wer"] > 0.75],
    }

    print("\n--- Error Distribution by Severity ---")
    for bucket_name, bucket_items in buckets.items():
        print(f"  {bucket_name}: {len(bucket_items)} utterances")

    # Sample proportionally from each bucket, min 3 per non-empty bucket
    sampled = []
    non_empty = {k: v for k, v in buckets.items() if v}
    per_bucket = max(3, min_samples // len(non_empty)) if non_empty else 0

    for bucket_name, bucket_items in non_empty.items():
        n = min(per_bucket, len(bucket_items))
        step = max(1, len(bucket_items) // n)
        selected = bucket_items[::step][:n]
        for s in selected:
            s["sampling_method"] = f"stratified_{bucket_name}"
            s["severity_bucket"] = bucket_name
        sampled.extend(selected)

    # If we still need more, take from largest bucket
    while len(sampled) < min_samples and errors:
        remaining = [e for e in errors if e not in sampled]
        if not remaining:
            break
        sampled.append(remaining[0])
        remaining.pop(0)

    print(f"\n[INFO] Sampled {len(sampled)} error utterances")
    return sampled


def save_error_samples(sampled, output_path=None):
    """Save sampled errors to JSON for analysis."""
    if output_path is None:
        output_path = os.path.join(RESULTS_DIR, "error_samples.json")

    output = []
    for i, s in enumerate(sampled):
        output.append({
            "id": i + 1,
            "reference": s["reference"],
            "prediction": s["prediction"],
            "wer": round(s.get("wer", 0), 4),
            "severity_bucket": s.get("severity_bucket", "unknown"),
            "sampling_method": s.get("sampling_method", "unknown"),
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Saved {len(output)} error samples to {output_path}")
    return output