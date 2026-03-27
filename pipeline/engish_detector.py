import re
import unicodedata



ENGLISH_DEVANAGARI_MAP = {
    # Technology
    "कंप्यूटर": "computer", "लैपटॉप": "laptop", "मोबाइल": "mobile",
    "फोन": "phone", "इंटरनेट": "internet", "वाईफाई": "wifi",
    "सॉफ्टवेयर": "software", "हार्डवेयर": "hardware", "ऐप": "app",
    "वेबसाइट": "website", "ईमेल": "email", "पासवर्ड": "password",
    "डाउनलोड": "download", "अपलोड": "upload", "ऑनलाइन": "online",
    "ऑफलाइन": "offline", "डेटा": "data", "सर्वर": "server",
    
    # Education
    "स्कूल": "school", "कॉलेज": "college", "यूनिवर्सिटी": "university",
    "टीचर": "teacher", "स्टूडेंट": "student", "क्लास": "class",
    "एग्जाम": "exam", "रिजल्ट": "result", "प्रोजेक्ट": "project",
    "असाइनमेंट": "assignment", "डिग्री": "degree", "कोर्स": "course",
    "सब्जेक्ट": "subject", "मार्क्स": "marks", "टॉपर": "topper",
    
    # Work
    "इंटरव्यू": "interview", "जॉब": "job", "ऑफिस": "office",
    "कंपनी": "company", "बॉस": "boss", "मीटिंग": "meeting",
    "सैलरी": "salary", "प्रमोशन": "promotion", "मैनेजर": "manager",
    "बिजनेस": "business", "क्लाइंट": "client", "डील": "deal",
    "टारगेट": "target", "रिपोर्ट": "report", "प्रेजेंटेशन": "presentation",
    
    # Daily life
    "प्रॉब्लम": "problem", "सॉल्व": "solve", "टाइम": "time",
    "प्लान": "plan", "शॉपिंग": "shopping", "मार्केट": "market",
    "हॉस्पिटल": "hospital", "डॉक्टर": "doctor", "पेशेंट": "patient",
    "ट्रेन": "train", "बस": "bus", "टिकट": "ticket",
    "होटल": "hotel", "रेस्टोरेंट": "restaurant", "बिल": "bill",
    "पार्टी": "party", "प्रोग्राम": "program", "इवेंट": "event",
    
    # Common adjectives/verbs in English
    "सॉरी": "sorry", "थैंक्स": "thanks", "प्लीज": "please",
    "ओके": "ok", "यस": "yes", "नो": "no",
    "गुड": "good", "बैड": "bad", "नाइस": "nice",
    "कूल": "cool", "ग्रेट": "great", "परफेक्ट": "perfect",
    "सीरियस": "serious", "इंपॉर्टेंट": "important",
    "स्पेशल": "special", "नॉर्मल": "normal",
    
    # Media
    "वीडियो": "video", "फोटो": "photo", "कैमरा": "camera",
    "म्यूजिक": "music", "मूवी": "movie", "शो": "show",
    "चैनल": "channel", "लाइव": "live", "स्टोरी": "story",
    
    # Nature/Location
    "एरिया": "area", "रोड": "road", "गार्डन": "garden",
    "पार्क": "park", "टेंट": "tent", "कैम्प": "camp",
    "लाइट": "light", "मिस्टेक": "mistake",
}

# Build reverse lookup
ENGLISH_WORDS_SET = set(ENGLISH_DEVANAGARI_MAP.keys())


def is_devanagari(char):
    """Check if a character is Devanagari."""
    return '\u0900' <= char <= '\u097F' or '\u0980' <= char <= '\u09FF'


def is_latin(char):
    """Check if a character is Latin/English."""
    return char.isascii() and char.isalpha()


def detect_script(word):
    """
    Detect the script of a word.
    Returns: 'devanagari', 'latin', 'mixed', or 'other'
    """
    has_devanagari = False
    has_latin = False

    for char in word:
        if is_devanagari(char):
            has_devanagari = True
        elif is_latin(char):
            has_latin = True

    if has_devanagari and has_latin:
        return "mixed"
    elif has_devanagari:
        return "devanagari"
    elif has_latin:
        return "latin"
    return "other"


def is_english_word_in_devanagari(word):
    """
    Determine if a Devanagari word is actually an English word
    transliterated into Hindi.

    Uses multiple strategies:
    1. Dictionary lookup
    2. Pattern-based detection (common English suffixes in Devanagari)
    3. Script detection for Roman-script words
    """
    # Clean word
    clean = word.strip("।,.!?\"'()[]")

    if not clean:
        return False, None

    # Strategy 1: Dictionary lookup
    if clean in ENGLISH_WORDS_SET:
        return True, ENGLISH_DEVANAGARI_MAP[clean]

    # Strategy 2: If word is in Latin script, it's English
    if detect_script(clean) == "latin":
        return True, clean.lower()

    # Strategy 3: Common English suffixes in Devanagari
    english_suffixes = [
        "शन", "मेंट", "नेस", "टिव", "ली", "फुल",
        "लेस", "इंग", "एबल", "ज़ेशन",
    ]
    # Only apply if word is long enough and has a suffix match
    if len(clean) > 4:
        for suffix in english_suffixes:
            if clean.endswith(suffix) and clean in ENGLISH_WORDS_SET:
                return True, ENGLISH_DEVANAGARI_MAP.get(clean, clean)

    # Strategy 4: Mixed script = definitely has English
    if detect_script(clean) == "mixed":
        return True, clean

    return False, None


def tag_english(text):
    """
    Tag English words in Hindi text with [EN] markers.

    Input:  "मेरा इंटरव्यू बहुत अच्छा गया और मुझे जॉब मिल गई"
    Output: "मेरा [EN]इंटरव्यू[/EN] बहुत अच्छा गया और मुझे [EN]जॉब[/EN] मिल गई"

    Args:
        text: Hindi text string

    Returns:
        text with English words tagged
    """
    words = text.split()
    tagged = []

    for word in words:
        is_eng, eng_word = is_english_word_in_devanagari(word)
        if is_eng:
            tagged.append(f"[EN]{word}[/EN]")
        else:
            tagged.append(word)

    return " ".join(tagged)


def extract_english_words(text):
    """
    Extract all English words from Hindi text.

    Returns:
        list of (devanagari_form, english_form) tuples
    """
    words = text.split()
    english_words = []

    for word in words:
        is_eng, eng_word = is_english_word_in_devanagari(word)
        if is_eng:
            english_words.append((word, eng_word))

    return english_words


def show_examples():
    """Print before/after examples for documentation."""
    examples = [
        "मेरा इंटरव्यू बहुत अच्छा गया और मुझे जॉब मिल गई",
        "ये प्रॉब्लम सॉल्व नहीं हो रहा",
        "स्कूल में टीचर ने प्रोजेक्ट दिया है",
        "कंप्यूटर पर ऑनलाइन क्लास चल रही है",
        "हम कैम्प में टेंट लगाकर रहे थे",
        "बस का टिकट लेना है मार्केट जाने के लिए",
    ]

    print("\n" + "=" * 70)
    print("ENGLISH WORD DETECTION EXAMPLES")
    print("=" * 70)

    for text in examples:
        tagged = tag_english(text)
        eng_words = extract_english_words(text)
        print(f"\n  INPUT:  {text}")
        print(f"  OUTPUT: {tagged}")
        if eng_words:
            print(f"  FOUND:  {', '.join(f'{d}({e})' for d, e in eng_words)}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    show_examples()