import re
from collections import Counter, defaultdict


def levenshtein_alignment(ref_words, hyp_words):
    """
    Compute word-level Levenshtein alignment between two word sequences.
    Returns list of (operation, ref_word, hyp_word) tuples.
    Operations: 'match', 'sub', 'ins', 'del'
    """
    n = len(ref_words)
    m = len(hyp_words)
    
    # DP table
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    ops = [[None] * (m + 1) for _ in range(n + 1)]
    
    for i in range(n + 1):
        dp[i][0] = i
        ops[i][0] = 'del'
    for j in range(m + 1):
        dp[0][j] = j
        ops[0][j] = 'ins'
    ops[0][0] = None
    
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i-1] == hyp_words[j-1]:
                dp[i][j] = dp[i-1][j-1]
                ops[i][j] = 'match'
            else:
                costs = [
                    (dp[i-1][j-1] + 1, 'sub'),
                    (dp[i-1][j] + 1, 'del'),
                    (dp[i][j-1] + 1, 'ins'),
                ]
                dp[i][j], ops[i][j] = min(costs, key=lambda x: x[0])
    
    # Backtrace
    alignment = []
    i, j = n, m
    while i > 0 or j > 0:
        op = ops[i][j]
        if op == 'match' or op == 'sub':
            alignment.append((op, ref_words[i-1], hyp_words[j-1]))
            i -= 1
            j -= 1
        elif op == 'del':
            alignment.append((op, ref_words[i-1], None))
            i -= 1
        elif op == 'ins':
            alignment.append((op, None, hyp_words[j-1]))
            j -= 1
        else:
            break
    
    alignment.reverse()
    return alignment


def are_phonetically_similar(word1, word2):
    """
    Check if two Hindi words are phonetically similar.
    Uses simple character overlap heuristic for Devanagari.
    """
    if not word1 or not word2:
        return False
    
    # Exact match
    if word1 == word2:
        return True
    
    # Character overlap ratio
    chars1 = set(word1)
    chars2 = set(word2)
    overlap = len(chars1 & chars2)
    total = max(len(chars1), len(chars2))
    
    if total == 0:
        return False
    
    return (overlap / total) > 0.6


def is_number_variant(word1, word2):
    """Check if two words are number variants (digit vs word form)."""
    hindi_num_map = {
        "शून्य": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4",
        "पाँच": "5", "पांच": "5", "छह": "6", "सात": "7", "आठ": "8",
        "नौ": "9", "दस": "10", "चौदह": "14",
    }
    
    if word1 in hindi_num_map and word2 == hindi_num_map[word1]:
        return True
    if word2 in hindi_num_map and word1 == hindi_num_map[word2]:
        return True
    
    return False


def build_lattice(model_outputs, reference=None):
    """
    Construct a lattice from multiple ASR model outputs.
    
    Each position (bin) in the lattice contains all valid alternatives
    seen at that alignment position across models.
    
    Alignment unit: WORD (justified because Hindi has clear word boundaries
    and word-level alignment preserves semantic meaning. Subword alignment
    would be too granular and phrase-level would lose alignment precision.)
    
    Args:
        model_outputs: list of transcript strings from N models
        reference: optional human reference transcript
    
    Returns:
        list of sets, each set containing valid alternatives at that position
    """
    if not model_outputs:
        return []
    
    # Use the first output as the alignment anchor (or reference if provided)
    anchor = reference.split() if reference else model_outputs[0].split()
    
    # Align each model output against the anchor
    all_alignments = []
    for output in model_outputs:
        hyp_words = output.split()
        alignment = levenshtein_alignment(anchor, hyp_words)
        all_alignments.append(alignment)
    
    # Build position-indexed bins
    # Each position corresponds to an anchor word
    max_positions = len(anchor)
    lattice = [set() for _ in range(max_positions)]
    
    # Add anchor words
    for i, word in enumerate(anchor):
        lattice[i].add(word)

    for alignment in all_alignments:
        pos = 0
        for op, ref_word, hyp_word in alignment:
            if op == 'match':
                if pos < max_positions:
                    lattice[pos].add(hyp_word)
                pos += 1
            elif op == 'sub':
                if pos < max_positions and hyp_word:
                    lattice[pos].add(hyp_word)
                    # Also add phonetic variants
                    if are_phonetically_similar(ref_word, hyp_word):
                        lattice[pos].add(hyp_word)
                pos += 1
            elif op == 'del':
                pos += 1
            elif op == 'ins':
                # Insertion: add to nearest position
                if pos > 0 and pos <= max_positions:
                    lattice[pos - 1].add(hyp_word)
                elif pos < max_positions:
                    lattice[pos].add(hyp_word)
    
    # Add number variants
    for i, bin_set in enumerate(lattice):
        additions = set()
        for word in bin_set:
            # Check number variants
            hindi_num_map = {
                "शून्य": "0", "एक": "1", "दो": "2", "तीन": "3",
                "चार": "4", "पाँच": "5", "पांच": "5", "छह": "6",
                "सात": "7", "आठ": "8", "नौ": "9", "दस": "10",
                "चौदह": "14",
            }
            if word in hindi_num_map:
                additions.add(hindi_num_map[word])
            for k, v in hindi_num_map.items():
                if word == v:
                    additions.add(k)
        bin_set.update(additions)
    
    return [list(s) for s in lattice]


def trust_model_consensus(lattice, model_outputs, reference, threshold=3):
    """
    Decide when to trust model agreement over the reference.
    
    If >= threshold models agree on a word at a position, and the
    reference has a different word, add the consensus word to the lattice.
    
    Args:
        lattice: current lattice (list of lists)
        model_outputs: list of transcript strings
        reference: human reference transcript
        threshold: minimum models that must agree
    
    Returns:
        updated lattice with consensus words added
    """
    ref_words = reference.split()
    
    # Count word votes at each position
    for pos in range(min(len(ref_words), len(lattice))):
        word_votes = Counter()
        
        for output in model_outputs:
            words = output.split()
            if pos < len(words):
                word_votes[words[pos]] += 1

        if word_votes:
            top_word, top_count = word_votes.most_common(1)[0]
            if top_count >= threshold and top_word != ref_words[pos]:
             
                if top_word not in lattice[pos]:
                    lattice[pos].append(top_word)
                    print(f"  [CONSENSUS] Pos {pos}: '{ref_words[pos]}' → "
                          f"added '{top_word}' ({top_count}/{len(model_outputs)} models agree)")
    
    return lattice


def print_lattice(lattice):
    """Pretty-print a lattice."""
    print("\nLATTICE:")
    for i, bin_items in enumerate(lattice):
        print(f"  [{i}] {bin_items}")