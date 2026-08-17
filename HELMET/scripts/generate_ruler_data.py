#!/usr/bin/env python3
"""
Generate RULER test files for HELMET benchmark.
Uses lm-eval's RULER task data generation functions.
"""

import json
import os
import sys
from pathlib import Path

# Add venv_bench to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'venv_bench', 'lib', 'python3.11', 'site-packages'))

from lm_eval.tasks.ruler import niah_utils, qa_utils, cwe_utils, fwe_utils, vt_utils

OUTPUT_DIR = Path(__file__).parent / "data" / "ruler"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_SEQ_LENGTH = 131072


def generate_niah_files():
    """Generate NIAH test files."""
    print("Generating NIAH files...")
    
    # Get tokenizer
    from lm_eval.tasks.ruler.common_utils import get_tokenizer
    tokenizer = get_tokenizer("gpt2")
    
    # Generate NIAH single 1
    print("  Generating niah_single_1...")
    samples = niah_utils.generate_samples(
        niah_utils.get_haystack(type_haystack="repeat"),
        max_seq_length=MAX_SEQ_LENGTH,
        template=niah_utils.TEMPLATE,
        type_haystack="repeat",
        type_needle_k="words",
        type_needle_v="numbers",
        num_samples=100,
        TOKENIZER=tokenizer,
    )
    with open(OUTPUT_DIR / "niah_single_1" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    # Generate NIAH single 2
    print("  Generating niah_single_2...")
    samples = niah_utils.generate_samples(
        niah_utils.get_haystack(type_haystack="essay"),
        max_seq_length=MAX_SEQ_LENGTH,
        template=niah_utils.TEMPLATE,
        type_haystack="essay",
        type_needle_k="words",
        type_needle_v="numbers",
        num_samples=100,
        TOKENIZER=tokenizer,
    )
    with open(OUTPUT_DIR / "niah_single_2" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    # Generate NIAH single 3
    print("  Generating niah_single_3...")
    samples = niah_utils.generate_samples(
        niah_utils.get_haystack(type_haystack="essay"),
        max_seq_length=MAX_SEQ_LENGTH,
        template=niah_utils.TEMPLATE,
        type_haystack="essay",
        type_needle_k="words",
        type_needle_v="uuids",
        num_samples=100,
        TOKENIZER=tokenizer,
    )
    with open(OUTPUT_DIR / "niah_single_3" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    # Generate NIAH multikey 1
    print("  Generating niah_multikey_1...")
    samples = niah_utils.generate_samples(
        niah_utils.get_haystack(type_haystack="essay"),
        max_seq_length=MAX_SEQ_LENGTH,
        template=niah_utils.TEMPLATE,
        type_haystack="essay",
        type_needle_k="words",
        type_needle_v="numbers",
        num_needle_k=4,
        num_samples=100,
        TOKENIZER=tokenizer,
    )
    with open(OUTPUT_DIR / "niah_multikey_1" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    # Generate NIAH multikey 2
    print("  Generating niah_multikey_2...")
    samples = niah_utils.generate_samples(
        niah_utils.get_haystack(type_haystack="needle"),
        max_seq_length=MAX_SEQ_LENGTH,
        template=niah_utils.TEMPLATE,
        type_haystack="needle",
        type_needle_k="words",
        type_needle_v="numbers",
        num_samples=100,
        TOKENIZER=tokenizer,
    )
    with open(OUTPUT_DIR / "niah_multikey_2" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    # Generate NIAH multikey 3
    print("  Generating niah_multikey_3...")
    samples = niah_utils.generate_samples(
        niah_utils.get_haystack(type_haystack="needle"),
        max_seq_length=MAX_SEQ_LENGTH,
        template=niah_utils.TEMPLATE,
        type_haystack="needle",
        type_needle_k="uuids",
        type_needle_v="uuids",
        num_samples=100,
        TOKENIZER=tokenizer,
    )
    with open(OUTPUT_DIR / "niah_multikey_3" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    # Generate NIAH multivalue
    print("  Generating niah_multivalue...")
    samples = niah_utils.generate_samples(
        niah_utils.get_haystack(type_haystack="essay"),
        max_seq_length=MAX_SEQ_LENGTH,
        template=niah_utils.TEMPLATE,
        type_haystack="essay",
        type_needle_k="words",
        type_needle_v="numbers",
        num_needle_v=4,
        num_samples=100,
        TOKENIZER=tokenizer,
    )
    with open(OUTPUT_DIR / "niah_multivalue" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    # Generate NIAH multiquery
    print("  Generating niah_multiquery...")
    samples = niah_utils.generate_samples(
        niah_utils.get_haystack(type_haystack="essay"),
        max_seq_length=MAX_SEQ_LENGTH,
        template=niah_utils.TEMPLATE,
        type_haystack="essay",
        type_needle_k="words",
        type_needle_v="numbers",
        num_needle_q=4,
        num_samples=100,
        TOKENIZER=tokenizer,
    )
    with open(OUTPUT_DIR / "niah_multiquery" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    print("NIAH files generated!")


def generate_qa_files():
    """Generate QA test files."""
    print("Generating QA files...")
    
    # Use the RULER task's custom_dataset to generate data
    kwargs = {"max_seq_lengths": [MAX_SEQ_LENGTH]}
    
    # Generate QA 1 (SQuAD)
    print("  Generating qa_1 (SQuAD)...")
    dataset_squad = qa_utils.get_squad(**kwargs)
    samples = list(dataset_squad["test"][:100])
    with open(OUTPUT_DIR / "qa_1" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    # Generate QA 2 (HotpotQA)
    print("  Generating qa_2 (HotpotQA)...")
    dataset_hotpot = qa_utils.get_hotpotqa(**kwargs)
    samples = list(dataset_hotpot["test"][:100])
    with open(OUTPUT_DIR / "qa_2" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    print("QA files generated!")


def generate_cwe_files():
    """Generate CWE test files."""
    print("Generating CWE files...")
    
    kwargs = {"max_seq_lengths": [MAX_SEQ_LENGTH]}
    dataset = cwe_utils.get_cw_dataset(**kwargs)
    samples = list(dataset["test"][:100])
    with open(OUTPUT_DIR / "cwe" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    print("CWE files generated!")


def generate_fwe_files():
    """Generate FWE test files."""
    print("Generating FWE files...")
    
    kwargs = {"max_seq_lengths": [MAX_SEQ_LENGTH]}
    dataset = fwe_utils.fwe_download(**kwargs)
    samples = list(dataset["test"][:100])
    with open(OUTPUT_DIR / "fwe" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    print("FWE files generated!")


def generate_vt_files():
    """Generate VT test files."""
    print("Generating VT files...")
    
    kwargs = {"max_seq_lengths": [MAX_SEQ_LENGTH]}
    dataset = vt_utils.get_vt_dataset(**kwargs)
    samples = list(dataset["test"][:100])
    with open(OUTPUT_DIR / "vt" / "validation_131072.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    
    print("VT files generated!")


if __name__ == "__main__":
    print(f"Generating RULER test files to {OUTPUT_DIR}")
    
    generate_niah_files()
    generate_qa_files()
    generate_cwe_files()
    generate_fwe_files()
    generate_vt_files()
    
    print("\nAll files generated!")
    print("Files location:", OUTPUT_DIR)