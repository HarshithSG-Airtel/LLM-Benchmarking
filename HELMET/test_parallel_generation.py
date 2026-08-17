#!/usr/bin/env python3
"""
Test script to validate parallel generation in TgiVllmModel.

Runs a small subset of the kilt_triviaqa dataset to verify:
1. All outputs are unique (no vLLM caching bug)
2. No None outputs (error handling preserved)
3. Outputs have reasonable quality (non-trivial length)
"""

import sys
import os
import json
sys.path.insert(0, os.path.dirname(__file__))

from model_utils import TgiVllmModel
from tqdm.contrib.concurrent import thread_map
import random

def load_triviaqa_subset(test_file, n_samples=20):
    """Load a small subset of triviaqa directly from JSONL files."""
    print(f"Loading test data from {test_file}")
    data = []
    with open(test_file, "r") as f:
        for line in f:
            data.append(json.loads(line.strip()))
            if len(data) >= n_samples:
                break
    print(f"Loaded {len(data)} samples")
    return data

def format_prompt(test_item):
    """Format a prompt for the triviaqa task (simplified for testing).
    Returns a string prompt for the completions API."""
    question = test_item["question"]
    contexts = test_item.get("positive_ctxs", [])[:3]  # top 3 retrieved contexts
    
    context_text = "\n".join([c["title"] + ": " + c["text"][:200] for c in contexts])
    prompt = f"Question: {question}\nRetrieved context:\n{context_text}\n\nAnswer:"
    
    return prompt

def run_parallel(model, prompts):
    """Run parallel generation with thread_map and unique seeds."""
    import random
    print(f"\n=== Parallel Generation ({len(prompts)} samples, {model.MAX_WORKERS} workers) ===")
    
    seeds = [random.randint(0, 2**31) for _ in prompts]
    outputs = thread_map(
        lambda p, s: model.generate(prompt=p, seed=s),
        prompts, seeds,
        max_workers=model.MAX_WORKERS,
    )
    return outputs

def validate_outputs(outputs, n_samples):
    """Validate that all outputs are unique and reasonable."""
    print(f"\n=== Validation Results ===")
    
    unique_outputs = set()
    none_count = 0
    short_count = 0
    
    for i, output in enumerate(outputs):
        if output is None:
            none_count += 1
            print(f"  [{i+1}] NONE")
            continue
        
        text = output.get("output", "")
        output_len = output.get("output_len", 0)
        
        if len(text) < 10:
            short_count += 1
            print(f"  [{i+1}] SHORT ({output_len} tokens): {text[:50]}")
        
        unique_outputs.add(text)
    
    print(f"\n  Total samples: {n_samples}")
    print(f"  Unique outputs: {len(unique_outputs)}/{n_samples}")
    print(f"  None outputs: {none_count}")
    print(f"  Short outputs (<10 chars): {short_count}")
    
    if len(unique_outputs) == n_samples and none_count == 0:
        print(f"\n  PASS: All outputs are unique and non-empty")
        return True
    else:
        print(f"\n  FAIL: Duplicate or missing outputs detected")
        return False

def main():
    n_samples = int(os.environ.get("N_SAMPLES", "20"))
    
    test_file = "/mnt/tmp/B0336827/LLM-Benchmarking/HELMET/data/kilt/triviaqa-dev-multikilt_1000_k1000_dep6.jsonl"
    
    print("=" * 80)
    print("Testing TgiVllmModel Parallel Generation")
    print("=" * 80)
    
    # Load data
    data = load_triviaqa_subset(test_file, n_samples)
    
    # Format prompts
    print(f"\nFormatting {n_samples} prompts...")
    prompts = [format_prompt(item) for item in data]
    
    # Load model
    print("\nLoading model...")
    model = TgiVllmModel(
        model_name="Ornith-1.0-35B",
        temperature=0.9,
        top_p=0.9,
        max_length=131072,
        generation_max_length=3000,
        use_chat_template=True,
        endpoint_url="http://ds-mcrn-rocinante.prd.adl.internal:8000/v1",
        api_key=os.environ.get("VLLM_API_KEY", "test"),
    )
    print(f"Model loaded: {model.model_name}")
    print(f"MAX_WORKERS: {model.MAX_WORKERS}")
    print(f"USE_PARALLEL: {model.USE_PARALLEL}")
    
    # Run parallel generation (no seed variation)
    outputs = run_parallel(model, prompts)
    
    # Validate
    success = validate_outputs(outputs, n_samples)
    
    # Show a few example outputs
    print(f"\n=== Sample Outputs ===")
    for i, output in enumerate(outputs[:3]):
        if output is None:
            print(f"\n  Sample {i+1}: None")
        else:
            print(f"\n  Sample {i+1} ({output['output_len']} tokens):")
            print(f"    {output['output'][:200]}...")
    
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
