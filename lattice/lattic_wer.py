from lattice.lattice_builder import levenshtein_alignment


def compute_standard_wer(reference, hypothesis):
    """Compute standard Word Error Rate."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    
    alignment = levenshtein_alignment(ref_words, hyp_words)
    
    errors = sum(1 for op, _, _ in alignment if op != 'match')
    total = len(ref_words)
    
    if total == 0:
        return 0.0
    
    return errors / total


def compute_lattice_wer(hypothesis, lattice):
    """
    Compute WER using lattice-based reference.
    
    A word is considered CORRECT if it matches ANY entry in the
    corresponding lattice bin at that position. This prevents unfair
    penalization for valid alternative transcriptions.
    
    Handles insertions and deletions using alignment between
    the hypothesis and the lattice positions.
    
    Args:
        hypothesis: model output string
        lattice: list of lists, each inner list contains valid alternatives
    
    Returns:
        lattice WER score (float)
    """
    hyp_words = hypothesis.split()
    
    if not lattice:
        return 1.0 if hyp_words else 0.0
    
    # Create a "best match" reference from lattice
    canonical_ref = [bin_items[0] for bin_items in lattice]
    
    # Align hypothesis against canonical reference
    alignment = levenshtein_alignment(canonical_ref, hyp_words)
    
    errors = 0
    total = len(canonical_ref)
    
    lattice_pos = 0
    for op, ref_word, hyp_word in alignment:
        if op == 'match':
            lattice_pos += 1
        elif op == 'sub':

            if lattice_pos < len(lattice) and hyp_word in lattice[lattice_pos]:
                # It's in the lattice — count as correct!
                pass
            else:
                errors += 1
            lattice_pos += 1
        elif op == 'del':
            # Word in reference but not in hypothesis — deletion error
            errors += 1
            lattice_pos += 1
        elif op == 'ins':
            # Extra word in hypothesis — insertion error
            errors += 1
    
    if total == 0:
        return 0.0
    
    return errors / total


def evaluate_models_with_lattice(model_outputs, reference, lattice):
    """
    Compute both standard WER and lattice WER for each model.
    
    Shows which models were unfairly penalized by rigid reference
    and would benefit from lattice-based evaluation.
    
    Args:
        model_outputs: dict of {model_name: transcript_string}
        reference: human reference transcript string
        lattice: lattice from lattice_builder
    
    Returns:
        dict of {model_name: {standard_wer, lattice_wer, improvement}}
    """
    results = {}
    
    print("\n" + "=" * 75)
    print(f"{'Model':<20} {'Standard WER':>15} {'Lattice WER':>15} {'Improvement':>15}")
    print("-" * 75)
    
    for model_name, output in model_outputs.items():
        std_wer = compute_standard_wer(reference, output)
        lat_wer = compute_lattice_wer(output, lattice)
        improvement = std_wer - lat_wer
        
        results[model_name] = {
            "standard_wer": round(std_wer, 4),
            "lattice_wer": round(lat_wer, 4),
            "improvement": round(improvement, 4),
        }
        
        # Arrow indicates direction of change
        arrow = "↓" if improvement > 0 else ("→" if improvement == 0 else "↑")
        print(f"  {model_name:<18} {std_wer:>14.4f} {lat_wer:>14.4f} {arrow} {improvement:>12.4f}")
    
    print("=" * 75)
    
    # Analysis
    reduced = [m for m, r in results.items() if r["improvement"] > 0]
    unchanged = [m for m, r in results.items() if r["improvement"] == 0]
    increased = [m for m, r in results.items() if r["improvement"] < 0]
    
    print(f"\n  WER Reduced (unfairly penalized): {reduced or 'None'}")
    print(f"  WER Unchanged:                    {unchanged or 'None'}")
    print(f"  WER Increased:                    {increased or 'None'}")
    
    return results


# ─── Demo 

def demo():
    """Run a demonstration of lattice WER computation."""
    from lattice.lattice_builder import build_lattice, trust_model_consensus
    
   
    reference = "उसने चौदह किताबें खरीदीं"
    
    model_outputs = {
        "Model_A": "उसने चौदह किताबें खरीदीं",  
        "Model_B": "उसने 14 किताबें खरीदी",       
        "Model_C": "उसने चौदह पुस्तकें खरीदीं", 
        "Model_D": "उसने चौदह किताबे खरीदीं",   
        "Model_E": "उसने चौदह किताबें खरीदी",   
    }
    
    print("Reference:", reference)
    print("\nModel Outputs:")
    for name, output in model_outputs.items():
        print(f"  {name}: {output}")

    outputs_list = list(model_outputs.values())
    lattice = build_lattice(outputs_list, reference)
    lattice = trust_model_consensus(lattice, outputs_list, reference, threshold=3)
    
    print("\nFinal Lattice:")
    for i, bin_items in enumerate(lattice):
        ref_word = reference.split()[i] if i < len(reference.split()) else "—"
        print(f"  [{i}] ref='{ref_word}' → alternatives: {bin_items}")
    
    # Evaluate
    evaluate_models_with_lattice(model_outputs, reference, lattice)


if __name__ == "__main__":
    demo()