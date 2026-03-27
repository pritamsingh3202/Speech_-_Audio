# spelling/spell_classifier.py — Hindi word spelling classifier (Q3)
# Classifies ~1,77,000 unique words as correctly/incorrectly spelled
# Multi-strategy approach with confidence scoring

import re
import csv
import json
import os
import unicodedata
from collections import defaultdict
from config import WORDS_FILE, SPELLING_OUTPUT, RESULTS_DIR


# ─── Devanagari Character Validation ─────────────────────────

# Valid Devanagari Unicode ranges
DEVANAGARI_CONSONANTS = set(chr(c) for c in range(0x0915, 0x093A))  # क to ह
DEVANAGARI_VOWELS = set(chr(c) for c in range(0x0904, 0x0915))     # अ to औ
DEVANAGARI_MATRAS = set(chr(c) for c in range(0x093E, 0x094E))     # ा to ौ
DEVANAGARI_SIGNS = {'\u094D', '\u0902', '\u0903', '\u0901', '\u093C', '\u094F', '\u0950'}
# virama, anusvara, visarga, chandrabindu, nukta, etc.
DEVANAGARI_DIGITS = set(chr(c) for c in range(0x0966, 0x0970))

ALL_VALID_DEVANAGARI = (
    DEVANAGARI_CONSONANTS | DEVANAGARI_VOWELS | DEVANAGARI_MATRAS |
    DEVANAGARI_SIGNS | DEVANAGARI_DIGITS
)

# Common English words transliterated to Devanagari (from Q2)
ENGLISH_IN_DEVANAGARI = {
    "कंप्यूटर", "लैपटॉप", "मोबाइल", "फोन", "इंटरनेट",
    "स्कूल", "कॉलेज", "टीचर", "स्टूडेंट", "प्रोजेक्ट",
    "इंटरव्यू", "जॉब", "ऑफिस", "कंपनी", "मीटिंग",
    "प्रॉब्लम", "टाइम", "डॉक्टर", "हॉस्पिटल", "होटल",
    "बस", "ट्रेन", "टिकट", "मार्केट", "शॉपिंग",
    "वीडियो", "फोटो", "कैमरा", "एरिया", "रोड",
    "पार्टी", "प्रोग्राम", "सॉरी", "थैंक्स", "प्लीज",
    "ऑनलाइन", "डाउनलोड", "पासवर्ड", "सॉफ्टवेयर", "ऐप",
    "बिजनेस", "मैनेजर", "क्लाइंट", "रिपोर्ट", "टारगेट",
    "सैलरी", "डील", "बिल", "गुड", "नाइस", "कूल",
}


# ─── Validation Rules ────────────────────────────────────────

def is_valid_devanagari_structure(word):
    """
    Check if word has valid Devanagari character patterns.
    
    Invalid patterns:
    - Consecutive matras (vowel signs) without consonant between
    - Starting with a matra (vowel sign)
    - Virama (halant) at word start
    - Non-Devanagari characters mixed in
    """
    if not word:
        return False, "Empty word"
    
    chars = list(word)
    
    # Check for non-Devanagari characters (excluding common punctuation)
    for c in chars:
        if c not in ALL_VALID_DEVANAGARI and not c.isspace() and c not in {'-', '.', '।'}:
            if c.isascii():
                return False, f"Contains ASCII character: '{c}'"
    
    # Check: word shouldn't start with a matra
    if chars[0] in DEVANAGARI_MATRAS:
        return False, "Starts with a vowel sign (matra)"
    
    # Check: word shouldn't start with virama
    if chars[0] == '\u094D':
        return False, "Starts with virama (halant)"
    
    # Check: consecutive matras
    for i in range(1, len(chars)):
        if chars[i] in DEVANAGARI_MATRAS and chars[i-1] in DEVANAGARI_MATRAS:
            return False, "Consecutive matras detected"
    
    return True, "Valid structure"


def is_reasonable_length(word):
    """Check if word length is reasonable for Hindi."""
    if len(word) < 1:
        return False, "Too short"
    if len(word) > 30:
        return False, "Unusually long (>30 chars)"
    return True, "Reasonable length"


def has_valid_consonant_clusters(word):
    """
    Check for unusually complex consonant clusters.
    Hindi allows up to 3-4 consonant clusters, but more is suspicious.
    """
    cluster_count = 0
    for c in word:
        if c == '\u094D':  # virama (halant)
            cluster_count += 1
        else:
            cluster_count = 0
        
        if cluster_count > 3:
            return False, "Excessive consonant clusters (>3 consecutive halants)"
    
    return True, "Valid clusters"


# ─── Main Classification ─────────────────────────────────────

def classify_word(word):
    """
    Classify a Hindi word as correctly or incorrectly spelled.
    
    Multi-strategy approach:
    1. Devanagari structure validation
    2. Length reasonability check
    3. Consonant cluster validation
    4. English transliteration recognition
    5. Common word pattern matching
    
    Args:
        word: Unicode string of a Hindi word
    
    Returns:
        (classification, confidence, reason)
        classification: "correct" or "incorrect"
        confidence: "high", "medium", or "low"
        reason: brief explanation
    """
    word = word.strip()
    
    if not word:
        return "incorrect", "high", "Empty word"
    
    # Normalize Unicode
    word = unicodedata.normalize("NFC", word)
    
    # ── Strategy 1: Check if it's a known English transliteration ──
    if word in ENGLISH_IN_DEVANAGARI:
        return "correct", "high", "Known English word in Devanagari (per guidelines)"
    
    # ── Strategy 2: Pure digit or number ──
    if word.isdigit() or all(c in DEVANAGARI_DIGITS for c in word):
        return "correct", "high", "Numeric value"
    
    # ── Strategy 3: Has ASCII letters (likely an error unless English) ──
    if any(c.isascii() and c.isalpha() for c in word):
        return "incorrect", "high", "Contains Roman/ASCII characters in Hindi text"
    
    # ── Strategy 4: Devanagari structure validation ──
    valid, reason = is_valid_devanagari_structure(word)
    if not valid:
        return "incorrect", "high", reason
    
    # ── Strategy 5: Length check ──
    valid, reason = is_reasonable_length(word)
    if not valid:
        return "incorrect", "medium", reason
    
    # ── Strategy 6: Consonant cluster check ──
    valid, reason = has_valid_consonant_clusters(word)
    if not valid:
        return "incorrect", "medium", reason
    
    # ── Strategy 7: Single character words ──
    if len(word) == 1:
        if word in DEVANAGARI_VOWELS or word in DEVANAGARI_CONSONANTS:
            return "correct", "medium", "Single valid Devanagari character"
        return "incorrect", "medium", "Single invalid character"
    
    # ── Strategy 8: Check for repeated characters (stuttering) ──
    if len(word) >= 4:
        for i in range(len(word) - 3):
            if word[i] == word[i+1] == word[i+2]:
                return "incorrect", "medium", "Triple repeated character (likely typo)"
    
    # ── Default: Assume correct if passes all checks ──
    # Words that look structurally valid but we can't fully verify
    if len(word) <= 5:
        return "correct", "medium", "Short word with valid Devanagari structure"
    
    return "correct", "low", "Valid structure but not in known dictionary"


def classify_word_list(words):
    """
    Classify a list of words.
    
    Args:
        words: list of word strings
    
    Returns:
        list of (word, classification, confidence, reason) tuples
    """
    results = []
    for word in words:
        classification, confidence, reason = classify_word(word)
        results.append((word, classification, confidence, reason))
    return results


def save_results_csv(results, output_path=None):
    """Save classification results to CSV."""
    if output_path is None:
        output_path = SPELLING_OUTPUT
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "classification", "confidence", "reason"])
        for word, classification, confidence, reason in results:
            writer.writerow([word, classification, confidence, reason])
    
    # Summary statistics
    correct = sum(1 for _, c, _, _ in results if c == "correct")
    incorrect = sum(1 for _, c, _, _ in results if c == "incorrect")
    
    confidence_dist = defaultdict(int)
    for _, _, conf, _ in results:
        confidence_dist[conf] += 1
    
    print(f"\n{'='*50}")
    print(f"SPELLING CLASSIFICATION RESULTS")
    print(f"{'='*50}")
    print(f"  Total words:     {len(results)}")
    print(f"  Correct:         {correct} ({100*correct/len(results):.1f}%)")
    print(f"  Incorrect:       {incorrect} ({100*incorrect/len(results):.1f}%)")
    print(f"\n  Confidence Distribution:")
    for conf in ["high", "medium", "low"]:
        print(f"    {conf}: {confidence_dist[conf]}")
    print(f"{'='*50}")
    print(f"  Saved to: {output_path}\n")
    
    return correct, incorrect


def review_low_confidence(results, n=50):
    """
    Review low-confidence classifications.
    Pull 40-50 words from the low-confidence bucket for manual review.
    
    Returns:
        list of low-confidence results for review
    """
    low_conf = [(w, c, conf, r) for w, c, conf, r in results if conf == "low"]
    
    # Sample systematically (every Nth)
    step = max(1, len(low_conf) // n)
    sample = low_conf[::step][:n]
    
    print(f"\n{'='*60}")
    print(f"LOW CONFIDENCE REVIEW ({len(sample)} words)")
    print(f"{'='*60}")
    
    for w, c, conf, r in sample:
        print(f"  {w:<20} → {c:<10} [{conf}] {r}")
    
    return sample


def load_words(file_path=None):
    """Load unique words from file (one word per line or JSON)."""
    path = file_path or WORDS_FILE
    
    if not os.path.exists(path):
        print(f"[WARN] Words file not found: {path}")
        return []
    
    # Try JSON first
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            return list(data.keys()) if isinstance(data, dict) else []
    
    # Plain text (one word per line)
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


if __name__ == "__main__":
    # Demo with sample words
    sample_words = [
        "कंप्यूटर",    # English in Devanagari — correct
        "नमस्ते",       # Common Hindi — correct
        "अच्छा",        # Common Hindi — correct
        "ाबच",          # Starts with matra — incorrect
        "हैललो",        # Unusual — low confidence
        "xyz",          # ASCII — incorrect
        "प्रोजेक्ट",    # English in Devanagari — correct
        "ककककककक",     # Repeated — incorrect
    ]
    
    results = classify_word_list(sample_words)
    for w, c, conf, r in results:
        print(f"{w:<15} → {c:<10} [{conf:<6}] {r}")