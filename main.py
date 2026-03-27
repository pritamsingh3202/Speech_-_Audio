# main.py — Unified pipeline runner for all 4 questions
# Usage: python main.py --question [1|2|3|4|all]

import sys
import os
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def run_q1(args):
    """Q1: Whisper fine-tuning and evaluation."""
    print("\n" + "=" * 60)
    print("  Q1: Whisper Fine-Tuning on Hindi ASR Data")
    print("=" * 60)

    from data.downloader import download_all
    from data.preprocessing import preprocess, prepare_hf_dataset, filter_by_duration
    from models.whisper_model import load_model
    from models.train import train_model
    from models.evaluate import evaluate_both_models, load_fleurs_test
    from analaysis.error_sampling import compute_per_utterance_wer, sample_errors, save_error_samples
    from analaysis.error_tanxonomy import build_taxonomy, propose_fixes, implement_repetition_fix, save_taxonomy

    # Step 1: Download data
    print("\n[Step 1] Downloading dataset...")
    samples = download_all(max_samples=args.max_samples)

    if not samples:
        print("[ERROR] No data downloaded. Please check dataset.json or URLs.")
        return

    # Step 2: Preprocess
    print("\n[Step 2] Preprocessing data...")
    samples = filter_by_duration(samples)

    # Step 3: Load model
    print("\n[Step 3] Loading Whisper model...")
    processor, pretrained_model, device = load_model()

    # Step 4: Prepare HF dataset
    print("\n[Step 4] Preparing training dataset...")
    train_dataset = prepare_hf_dataset(samples, processor)

    if train_dataset is None:
        print("[ERROR] Failed to prepare dataset")
        return

    # Step 5: Fine-tune (skip with --skip-train)
    if not args.skip_train:
        print("\n[Step 5] Fine-tuning Whisper-small...")
        finetuned_model = train_model(pretrained_model, train_dataset, processor=processor)
    else:
        print("\n[Step 5] Skipping training (--skip-train)")
        finetuned_model = pretrained_model

    # Step 6: Evaluate on FLEURS
    print("\n[Step 6] Evaluating on FLEURS Hindi...")
    # Reload pretrained for fair comparison
    _, fresh_pretrained, _ = load_model()
    eval_results = evaluate_both_models(processor, fresh_pretrained, finetuned_model, device)

    # Step 7: Error analysis
    print("\n[Step 7] Error analysis...")
    results_with_wer = compute_per_utterance_wer(eval_results["finetuned_results"])
    error_samples = sample_errors(results_with_wer, min_samples=25)
    save_error_samples(error_samples)

    # Step 8: Error taxonomy
    print("\n[Step 8] Building error taxonomy...")
    taxonomy = build_taxonomy(error_samples)
    fixes = propose_fixes(taxonomy)
    save_taxonomy(taxonomy, fixes)

    # Step 9: Implement fix (repetition removal)
    print("\n[Step 9] Implementing repetition fix...")
    print("  Before/after on error examples:")
    for sample in error_samples[:5]:
        pred = sample["prediction"]
        fixed = implement_repetition_fix(pred)
        if fixed != pred:
            print(f"    BEFORE: {pred[:60]}")
            print(f"    AFTER:  {fixed[:60]}")
            print()


def run_q2(args):
    """Q2: ASR cleanup pipeline."""
    print("\n" + "=" * 60)
    print("  Q2: ASR Cleanup Pipeline")
    print("=" * 60)

    from pipeline.number_normalizer import normalize_numbers, show_examples as show_num_examples
    from pipeline.engish_detector import tag_english, show_examples as show_eng_examples

    # Show number normalization examples
    show_num_examples()

    # Show English detection examples
    show_eng_examples()

    # Process sample text
    sample_texts = [
        "मेरे पास तीन सौ चौवन रुपये हैं और मुझे इंटरव्यू के लिए जाना है",
        "दो-चार बातें करनी हैं प्रॉब्लम सॉल्व करने के लिए",
        "पच्चीस दिन हो गए कॉलेज नहीं गया",
        "एक हज़ार रुपये दो और मोबाइल खरीदो",
    ]

    print("\n" + "=" * 60)
    print("FULL PIPELINE (Number Norm → English Tag)")
    print("=" * 60)

    for text in sample_texts:
        step1 = normalize_numbers(text)
        step2 = tag_english(step1)
        print(f"\n  INPUT:    {text}")
        print(f"  NUMBERS:  {step1}")
        print(f"  ENGLISH:  {step2}")


def run_q3(args):
    """Q3: Spelling classifier."""
    print("\n" + "=" * 60)
    print("  Q3: Hindi Spelling Classifier")
    print("=" * 60)

    from spelling.spell_classifier import (
        load_words, classify_word_list, save_results_csv, review_low_confidence
    )

    # Load words
    words = load_words(args.words_file)

    if not words:
        print("[INFO] No words file found. Running with demo words...")
        words = [
            "नमस्ते", "अच्छा", "कंप्यूटर", "ाबच", "xyz",
            "प्रोजेक्ट", "ककककककक", "हैललो", "मोबाइल", "स्कूल",
            "पानी", "खाना", "जाना", "करना", "देना",
            "लेना", "बोलना", "सुनना", "पढ़ना", "लिखना",
        ]

    print(f"[INFO] Classifying {len(words)} words...")
    results = classify_word_list(words)
    save_results_csv(results)

    # Review low confidence
    review_low_confidence(results)


def run_q4(args):
    """Q4: Lattice-based WER."""
    print("\n" + "=" * 60)
    print("  Q4: Lattice-Based WER Evaluation")
    print("=" * 60)

    from lattice.lattic_wer import demo
    demo()


def main():
    parser = argparse.ArgumentParser(
        description="Hindi ASR Pipeline — Josh Talks Assignment"
    )
    parser.add_argument(
        "--question", "-q",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Which question to run (1-4 or 'all')"
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Max samples to download (Q1)"
    )
    parser.add_argument(
        "--skip-train", action="store_true",
        help="Skip model training (Q1)"
    )
    parser.add_argument(
        "--words-file", type=str, default=None,
        help="Path to unique words file (Q3)"
    )

    args = parser.parse_args()

    question = args.question

    if question in ("1", "all"):
        run_q1(args)
    if question in ("2", "all"):
        run_q2(args)
    if question in ("3", "all"):
        run_q3(args)
    if question in ("4", "all"):
        run_q4(args)

    print("\n✅ Done!")


if __name__ == "__main__":
    main()