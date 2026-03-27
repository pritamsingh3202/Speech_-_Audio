
import re
import unicodedata


ONES = {
    "\u0936\u0942\u0928\u094d\u092f": 0,
    "\u090f\u0915": 1,
    "\u0926\u094b": 2,
    "\u0924\u0940\u0928": 3,
    "\u091a\u093e\u0930": 4,
    "\u092a\u093e\u0901\u091a": 5,
    "\u092a\u093e\u0902\u091a": 5,
    "\u091b\u0939": 6,
    "\u091b\u0903": 6,
    "\u0938\u093e\u0924": 7,
    "\u0906\u0920": 8,
    "\u0928\u094c": 9,
}

TEENS = {
    "\u0926\u0938": 10,
    "\u0917\u094d\u092f\u093e\u0930\u0939": 11,
    "\u092c\u093e\u0930\u0939": 12,
    "\u0924\u0947\u0930\u0939": 13,
    "\u091a\u094c\u0926\u0939": 14,
    "\u092a\u0902\u0926\u094d\u0930\u0939": 15,
    "\u0938\u094b\u0932\u0939": 16,
    "\u0938\u0924\u094d\u0930\u0939": 17,
    "\u0905\u0920\u093e\u0930\u0939": 18,
    "\u0909\u0928\u094d\u0928\u0940\u0938": 19,
}

SPECIAL_TENS = {
    "\u092c\u0940\u0938": 20,
    "\u092a\u091a\u094d\u091a\u0940\u0938": 25,
    "\u0924\u0940\u0938": 30,
    "\u091a\u093e\u0932\u0940\u0938": 40,
    "\u092a\u091a\u093e\u0938": 50,
    "\u0938\u093e\u0920": 60,
    "\u0938\u0924\u094d\u0924\u0930": 70,
    "\u0905\u0938\u094d\u0938\u0940": 80,
    "\u0928\u092c\u094d\u092c\u0947": 90,
    "\u091a\u094c\u0935\u0928": 54,
}

MULTIPLIERS = {
    "\u0938\u094c": 100,
    "\u0939\u091c\u093c\u093e\u0930": 1000,
    "\u0939\u091c\u093e\u0930": 1000,
    "\u0932\u093e\u0916": 100000,
    "\u0915\u0930\u094b\u0921\u093c": 10000000,
}

# Merge all
ALL_NUMBER_WORDS = {}
ALL_NUMBER_WORDS.update(ONES)
ALL_NUMBER_WORDS.update(TEENS)
ALL_NUMBER_WORDS.update(SPECIAL_TENS)
ALL_NUMBER_WORDS.update(MULTIPLIERS)


def normalize_input(text):
    """Normalize Unicode to NFC form for consistent matching."""
    return unicodedata.normalize("NFC", text)


def is_number_word(word):
    """Check if a word is a Hindi number word."""
    return normalize_input(word) in ALL_NUMBER_WORDS


def is_idiomatic_number(text, start_idx, words):
    """Check if number at position is part of an idiom (should NOT convert)."""
    word = words[start_idx]
    if "-" in word:
        parts = word.split("-")
        if all(normalize_input(p) in ALL_NUMBER_WORDS for p in parts):
            return True
    if start_idx + 1 < len(words):
        next_word = normalize_input(words[start_idx + 1])
        curr_word = normalize_input(word)
        do = normalize_input("\u0926\u094b")
        char_w = normalize_input("\u091a\u093e\u0930")
        ek = normalize_input("\u090f\u0915")
        idiomatic_nouns = {
            normalize_input("\u092c\u093e\u0924\u0947\u0902"),
            normalize_input("\u0915\u0926\u092e"),
        }
        if curr_word == do and next_word in idiomatic_nouns:
            return True
        if curr_word == char_w and next_word in {
            normalize_input("\u0932\u094b\u0917"),
            normalize_input("\u0926\u093f\u0928"),
        }:
            return True
        if curr_word == ek and next_word == normalize_input("\u092c\u093e\u0924"):
            return True
    return False


def parse_compound_number(words, start_idx):
    """Parse compound Hindi number starting at start_idx. Returns (value, words_consumed)."""
    total = 0
    current = 0
    consumed = 0
    i = start_idx
    while i < len(words):
        word = normalize_input(words[i])
        if word in ONES or word in TEENS or word in SPECIAL_TENS:
            current = ALL_NUMBER_WORDS[word]
            consumed += 1
            i += 1
        elif word in MULTIPLIERS:
            multiplier = MULTIPLIERS[word]
            if current == 0:
                current = 1
            if multiplier >= 100:
                current *= multiplier
                if multiplier >= 1000:
                    total += current
                    current = 0
            consumed += 1
            i += 1
        else:
            break
    total += current
    return total, consumed


def normalize_numbers(text):
    """Convert Hindi number words to digits in text."""
    text = normalize_input(text)
    words = text.split()
    output = []
    i = 0
    while i < len(words):
        word = words[i]
        norm_word = normalize_input(word)
        if norm_word in ALL_NUMBER_WORDS or (
            "-" in word and any(normalize_input(p) in ALL_NUMBER_WORDS for p in word.split("-"))
        ):
            if is_idiomatic_number(text, i, words):
                output.append(word)
                i += 1
                continue
            value, consumed = parse_compound_number(words, i)
            if consumed > 0 and value > 0:
                output.append(str(value))
                i += consumed
            else:
                output.append(word)
                i += 1
        else:
            output.append(word)
            i += 1
    return " ".join(output)


def show_examples():
    """Print before/after examples."""
    examples = [
        ("\u092e\u0947\u0930\u0947 \u092a\u093e\u0938 \u0926\u094b \u0915\u093f\u0924\u093e\u092c\u0947\u0902 \u0939\u0948\u0902", "Simple: do -> 2"),
        ("\u0924\u0940\u0928 \u0938\u094c \u091a\u094c\u0935\u0928 \u0932\u094b\u0917 \u0906\u090f", "Compound: teen sau chauvan -> 354"),
        ("\u092a\u091a\u094d\u091a\u0940\u0938 \u0926\u093f\u0928 \u0939\u094b \u0917\u090f", "Compound: pachchees -> 25"),
        ("\u090f\u0915 \u0939\u091c\u093c\u093e\u0930 \u0930\u0941\u092a\u092f\u0947", "Compound: ek hazaar -> 1000"),
    ]
    print("NUMBER NORMALIZATION EXAMPLES")
    for text, desc in examples:
        result = normalize_numbers(text)
        print(f"  {desc}")
        print(f"  BEFORE: {text}")
        print(f"  AFTER:  {result}")
        print()


if __name__ == "__main__":
    show_examples()
