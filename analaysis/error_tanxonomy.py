# analaysis/error_taxonomy.py — Error categorization and taxonomy for Q1(e-g)
# Builds an error taxonomy from observed errors, proposes fixes, and implements one

import re
import json
import os
from collections import defaultdict
from config import RESULTS_DIR


# ─── Error Categories ────────────────────────────────────────

def detect_number_error(ref, pred):
    """Check if error involves number words vs digits."""
    hindi_numbers = {"शून्य", "एक", "दो", "तीन", "चार", "पाँच", "पांच", "छह", "सात",
                     "आठ", "नौ", "दस", "बीस", "तीस", "चालीस", "पचास", "साठ", "सत्तर",
                     "अस्सी", "नब्बे", "सौ", "हज़ार", "हजार", "लाख", "करोड़"}
    ref_words = set(ref.split())
    pred_words = set(pred.split())
    ref_nums = ref_words & hindi_numbers
    pred_nums = pred_words & hindi_numbers
    has_digit_ref = bool(re.search(r'\d+', ref))
    has_digit_pred = bool(re.search(r'\d+', pred))
    return bool(ref_nums or pred_nums or has_digit_ref or has_digit_pred)


def detect_insertion_deletion(ref, pred):
    """Check if error is primarily insertion or deletion."""
    ref_len = len(ref.split())
    pred_len = len(pred.split())
    diff = abs(ref_len - pred_len)
    if diff == 0:
        return None
    if pred_len > ref_len:
        return "insertion"
    return "deletion"


def detect_partial_word_error(ref, pred):
    """Check if prediction contains partial/truncated words."""
    pred_words = pred.split()
    for w in pred_words:
        if len(w) <= 1 and w not in {"।", "a", "I", "ा", "े", "ो"}:
            return True
    return False


def detect_english_word_error(ref, pred):
    """Check if error involves English words written differently."""
    # Common English words in Devanagari
    eng_devanagari = {"इंटरव्यू", "कंप्यूटर", "प्रॉब्लम", "जॉब", "स्कूल", "कॉलेज",
                      "टीचर", "स्टूडेंट", "प्रोजेक्ट", "एरिया", "टेंट", "कैम्प",
                      "लाइट", "मिस्टेक", "रोड"}
    ref_words = set(ref.split())
    pred_words = set(pred.split())
    return bool((ref_words | pred_words) & eng_devanagari)


def detect_homophone_error(ref, pred):
    """Check if words sound similar but are spelled differently."""
    ref_words = ref.split()
    pred_words = pred.split()
    # Simple check: share first and last character but differ in middle
    for rw, pw in zip(ref_words, pred_words):
        if rw != pw and len(rw) > 2 and len(pw) > 2:
            if rw[0] == pw[0] and rw[-1] == pw[-1]:
                return True
    return False


def detect_repetition_error(ref, pred):
    """Check if prediction has repeated phrases not in reference."""
    pred_words = pred.split()
    for i in range(len(pred_words) - 1):
        if pred_words[i] == pred_words[i + 1]:
            ref_words = ref.split()
            # Check if repetition exists in reference
            found_in_ref = False
            for j in range(len(ref_words) - 1):
                if ref_words[j] == ref_words[j + 1] == pred_words[i]:
                    found_in_ref = True
                    break
            if not found_in_ref:
                return True
    return False


# ─── Main Categorization ─────────────────────────────────────

def categorize_error(ref, pred):
    """
    Categorize an error into one or more categories.
    Categories emerge from the data itself.

    Returns:
        list of (category, reasoning) tuples
    """
    categories = []

    # 1. Number-related errors
    if detect_number_error(ref, pred):
        categories.append(("Number Error",
            "Mismatch in number words or digits between ref and pred"))

    # 2. Insertion/Deletion
    ins_del = detect_insertion_deletion(ref, pred)
    if ins_del == "insertion":
        categories.append(("Insertion Error",
            f"Prediction has {len(pred.split()) - len(ref.split())} extra words"))
    elif ins_del == "deletion":
        categories.append(("Deletion Error",
            f"Prediction is missing {len(ref.split()) - len(pred.split())} words"))

    # 3. Partial word errors
    if detect_partial_word_error(ref, pred):
        categories.append(("Partial/Truncated Word",
            "Prediction contains incomplete or single-character fragments"))

    # 4. English word errors
    if detect_english_word_error(ref, pred):
        categories.append(("English Word Error",
            "Mismatch in transliterated English words in Devanagari"))

    # 5. Homophone confusion
    if detect_homophone_error(ref, pred):
        categories.append(("Homophone Confusion",
            "Words sound similar but spelled differently"))

    # 6. Word repetition
    if detect_repetition_error(ref, pred):
        categories.append(("Repetition Error",
            "Model repeats words/phrases not present in reference"))

    # 7. Default: substitution
    if not categories:
        categories.append(("Substitution Error",
            "One or more words replaced with different words"))

    return categories


def build_taxonomy(error_samples):
    """
    Build a full error taxonomy from sampled errors.

    Args:
        error_samples: list of dicts with 'reference' and 'prediction'

    Returns:
        dict mapping category -> list of examples
    """
    taxonomy = defaultdict(list)

    for sample in error_samples:
        ref = sample["reference"]
        pred = sample["prediction"]
        categories = categorize_error(ref, pred)

        for cat, reason in categories:
            taxonomy[cat].append({
                "reference": ref,
                "prediction": pred,
                "wer": sample.get("wer", 0),
                "reasoning": reason,
            })

    # Print summary
    print("\n" + "=" * 60)
    print("ERROR TAXONOMY")
    print("=" * 60)

    for cat, examples in sorted(taxonomy.items(), key=lambda x: -len(x[1])):
        print(f"\n📌 {cat} ({len(examples)} occurrences)")
        print("-" * 50)
        # Show up to 5 examples
        for ex in examples[:5]:
            print(f"  REF:  {ex['reference'][:80]}")
            print(f"  PRED: {ex['prediction'][:80]}")
            print(f"  WHY:  {ex['reasoning']}")
            print()

    return dict(taxonomy)


def propose_fixes(taxonomy):
    """
    Propose fixes for the top 3 most frequent error types.

    Returns:
        list of (category, fix_description) tuples
    """
    sorted_cats = sorted(taxonomy.items(), key=lambda x: -len(x[1]))
    fixes = []

    fix_proposals = {
        "Number Error": (
            "Implement a post-processing number normalization layer that maps "
            "Hindi number words (एक, दो, तीन, etc.) to digits and vice versa "
            "before WER comparison. Also add number-specific training augmentation."
        ),
        "Insertion Error": (
            "Add a length penalty during beam search decoding to discourage "
            "the model from generating significantly more tokens than expected. "
            "Fine-tune with more varied-length utterances."
        ),
        "Deletion Error": (
            "Lower the end-of-sequence probability threshold and increase "
            "max_new_tokens. Add training examples with longer transcriptions "
            "to reduce premature stopping."
        ),
        "Partial/Truncated Word": (
            "Apply a post-processing step that merges single-character fragments "
            "with adjacent words. These often result from tokenization artifacts "
            "in Devanagari script processing."
        ),
        "English Word Error": (
            "Create a lookup dictionary of common English-to-Devanagari "
            "transliterations and apply as post-processing. Add more "
            "code-mixed Hindi-English training data."
        ),
        "Homophone Confusion": (
            "Implement a phonetic similarity-based post-correction using "
            "Soundex-like algorithm adapted for Devanagari. Use language "
            "model scoring to pick the more likely variant."
        ),
        "Repetition Error": (
            "Apply repeat penalty during generation (repetition_penalty=1.2). "
            "Post-process to detect and remove consecutive repeated phrases."
        ),
        "Substitution Error": (
            "Increase training data diversity and apply text augmentation. "
            "Use a Hindi language model for post-correction of unlikely "
            "word sequences."
        ),
    }

    print("\n" + "=" * 60)
    print("PROPOSED FIXES (Top 3)")
    print("=" * 60)

    for cat, examples in sorted_cats[:3]:
        fix = fix_proposals.get(cat, "Collect more targeted training data for this error type.")
        fixes.append((cat, fix))
        print(f"\n🔧 {cat} ({len(examples)} occurrences)")
        print(f"   FIX: {fix}")

    return fixes


def implement_repetition_fix(text):
    """
    Implement Fix: Remove consecutive repeated words/phrases.
    This is one of the proposed fixes that can be immediately implemented.

    Args:
        text: prediction text

    Returns:
        cleaned text with repeated consecutive words removed
    """
    words = text.split()
    if not words:
        return text

    cleaned = [words[0]]
    for i in range(1, len(words)):
        if words[i] != words[i - 1]:
            cleaned.append(words[i])

    # Also check for repeated bigrams
    result = cleaned
    if len(result) >= 4:
        final = list(result[:2])
        for i in range(2, len(result)):
            # Check if current bigram matches previous bigram
            if i >= 3 and result[i-1] == result[i-3] and result[i] == result[i-2]:
                continue
            final.append(result[i])
        result = final

    return " ".join(result)


def save_taxonomy(taxonomy, fixes, output_path=None):
    """Save taxonomy and fixes to JSON."""
    if output_path is None:
        output_path = os.path.join(RESULTS_DIR, "error_taxonomy.json")

    output = {
        "taxonomy": {},
        "fixes": []
    }

    for cat, examples in taxonomy.items():
        output["taxonomy"][cat] = {
            "count": len(examples),
            "examples": examples[:5],  # Top 5 examples per category
        }

    for cat, fix in fixes:
        output["fixes"].append({"category": cat, "fix": fix})

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Saved taxonomy to {output_path}")