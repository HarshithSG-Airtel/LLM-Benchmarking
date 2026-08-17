#!/usr/bin/env python3
"""
Test parallel generation on all 4 rag benchmark datasets (10 examples each).

Datasets from rag.yaml:
- kilt_nq
- kilt_triviaqa
- kilt_hotpotqa
- kilt_popqa_3
"""

import sys
import os
import json
sys.path.insert(0, os.path.dirname(__file__))

from model_utils import TgiVllmModel
from tqdm.contrib.concurrent import thread_map
import random

DATASETS = [
    {
        "name": "kilt_nq",
        "test_file": "data/kilt/nq-dev-multikilt_1000_k1000_dep6.jsonl",
    },
    {
        "name": "kilt_triviaqa",
        "test_file": "data/kilt/triviaqa-dev-multikilt_1000_k1000_dep6.jsonl",
    },
    {
        "name": "kilt_hotpotqa",
        "test_file": "data/kilt/hotpotqa-dev-multikilt_1000_k1000_dep3.jsonl",
    },
    {
        "name": "kilt_popqa_3",
        "test_file": "data/kilt/popqa_test_1000_k1000_dep6.jsonl",
    },
]

def load_subset(test_file, n=10):
    """Load a small subset of samples from a JSONL file."""
    print(f"  Loading {test_file}...")
    data = []
    with open(test_file, "r") as f:
        for line in f:
            data.append(json.loads(line.strip()))
            if len(data) >= n:
                break
    print(f"  Loaded {len(data)} samples")
    return data

def format_prompt(item, dataset_name):
    """Format a prompt based on dataset type."""
    question = item["question"]
    contexts = item.get("positive_ctxs", [])[:3]
    
    context_text = "\n".join([c["title"] + ": " + c["text"][:200] for c in contexts])
    prompt = f"Question: {question}\nRetrieved context:\n{context_text}\n\nAnswer:"
    
    return prompt

def validate_outputs(outputs, dataset_name):
    """Validate that all outputs are unique and reasonable."""
    unique_outputs = set()
    none_count = 0
    
    for i, output in enumerate(outputs):
        if output is None:
            none_count += 1
            print(f"    [{i+1}] NONE")
            continue
        
        text = output.get("output", "")
        unique_outputs.add(text)
    
    if len(unique_outputs) == len(outputs) and none_count == 0:
        print(f"  PASS: {len(unique_outputs)}/{len(outputs)} unique outputs")
        return True
    else:
        print(f"  FAIL: {len(unique_outputs)}/{len(outputs)} unique, {none_count} None")
        return False

def main():
    n_samples = 10
    
    print("=" * 80)
    print("Testing Parallel Generation on All 4 Rag Datasets")
    print("=" * 80)
    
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
    
    all_passed = True
    
    for dataset in DATASETS:
        print(f"\n{'='*80}")
        print(f"Dataset: {dataset['name']}")
        print(f"{'='*80}")
        
        # Load data
        data = load_subset(dataset['test_file'], n_samples)
        
        # Format prompts
        prompts = [format_prompt(item, dataset['name']) for item in data]
        
        # Generate seeds
        seeds = [random.randint(0, 2**31) for _ in prompts]
        
        # Run parallel generation
        print(f"\n  Generating {n_samples} samples with {model.MAX_WORKERS} workers...")
        outputs = thread_map(
            lambda p, s: model.generate(prompt=p, seed=s),
            prompts, seeds,
            max_workers=model.MAX_WORKERS,
        )
        
        # Validate
        passed = validate_outputs(outputs, dataset['name'])
        all_passed = all_passed and passed
        
        # Show one example output
        if outputs and outputs[0] and outputs[0].get("output"):
            print(f"\n  Sample output (first 200 chars):")
            print(f"    {outputs[0]['output'][:200]}...")
    
    print(f"\n{'='*80}")
    if all_passed:
        print("ALL DATASETS PASSED: Parallel generation works correctly")
    else:
        print("SOME DATASETS FAILED: Check above for details")
    print(f"{'='*80}")
    
    sys.exit(0 if all_passed else 1)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
