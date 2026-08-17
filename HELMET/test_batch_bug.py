#!/usr/bin/env python3
"""
Simple test to verify if sequential generation fixes the batch bug.

Tests a small subset of the recall task to see if:
1. Sequential generation produces different outputs for different inputs
2. Threaded generation (current code) produces the same output for all inputs
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from model_utils import TgiVllmModel, format_chat
from data import load_json_kv
from openai import OpenAI
from tqdm.contrib.concurrent import thread_map

def test_batch_generation():
    """Test if batch generation produces different outputs for different inputs."""
    
    print("=" * 80)
    print("Testing HELMET Batch Generation Bug")
    print("=" * 80)
    
    # Load data
    print("\n1. Loading data...")
    data = load_json_kv("data/json_kv/test_k1800_dep6.jsonl", shots=2, max_test_samples=5)
    print(f"   Loaded {len(data['data'])} samples")
    
    # Load model
    print("\n2. Loading model...")
    model = TgiVllmModel(
        model_name="Ornith-1.0-35B",
        temperature=0.9,
        top_p=0.9,
        max_length=131072,
        generation_max_length=100,
        use_chat_template=True,
        endpoint_url="http://ds-mcrn-rocinante.prd.adl.internal:8000/v1",
        api_key=os.environ.get("VLLM_API_KEY", "test")
    )
    print(f"   Model loaded: {model.model_name}")
    
    # Prepare inputs for first 5 samples
    print("\n3. Preparing inputs for first 5 samples...")
    inputs = []
    for i in range(5):
        test_item = data['data'][i]
        input_text = data['prompt_template'].format(**test_item)
        prompt = format_chat(input_text, system_message=None)
        inputs_text = "\n".join([f"Role: {x['role']}\nContent: {x['content']}" for x in prompt])
        
        inputs.append(inputs_text)
        
        print(f"   Sample {i}: answer={test_item['answer'][:20]}..., input ends with: {repr(input_text[-60:])}")
    
    # Test 1: Sequential generation (proposed fix)
    print("\n4. Testing SEQUENTIAL generation (proposed fix)...")
    print("   Generating outputs sequentially...")
    outputs_sequential = []
    for i, inp in enumerate(inputs):
        output = model.generate(inputs=inp)
        outputs_sequential.append(output)
        print(f"   Sample {i}: output_len={output['output_len']}, output={repr(output['output'][:50])}")
    
    # Check if outputs are different
    unique_outputs = set(o['output'] for o in outputs_sequential)
    print(f"\n   Unique outputs: {len(unique_outputs)}/5")
    if len(unique_outputs) == 5:
        print("   ✅ SEQUENTIAL: All outputs are DIFFERENT (correct!)")
    else:
        print(f"   ❌ SEQUENTIAL: Only {len(unique_outputs)} unique outputs (bug still present!)")
    
    # Test 2: Threaded generation (current code)
    print("\n5. Testing THREADED generation (current code)...")
    print("   Generating outputs with thread_map (32 workers)...")
    outputs_threaded = thread_map(model.generate, inputs, max_workers=32)
    
    for i, output in enumerate(outputs_threaded):
        print(f"   Sample {i}: output_len={output['output_len']}, output={repr(output['output'][:50])}")
    
    # Check if outputs are different
    unique_outputs_threaded = set(o['output'] for o in outputs_threaded)
    print(f"\n   Unique outputs: {len(unique_outputs_threaded)}/5")
    if len(unique_outputs_threaded) == 5:
        print("   ✅ THREADED: All outputs are DIFFERENT (correct!)")
    else:
        print(f"   ❌ THREADED: Only {len(unique_outputs_threaded)} unique outputs (bug confirmed!)")
    
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"Sequential generation: {len(unique_outputs)} unique outputs / 5 samples")
    print(f"Threaded generation:   {len(unique_outputs_threaded)} unique outputs / 5 samples")
    print()
    
    if len(unique_outputs) == 5 and len(unique_outputs_threaded) < 5:
        print("✅ CONFIRMED: Sequential generation fixes the bug!")
        print("   The bug is in thread_map with 32 workers.")
        return True
    elif len(unique_outputs) < 5 and len(unique_outputs_threaded) < 5:
        print("❌ BOTH methods have the bug.")
        print("   The issue might be in the model or vLLM server caching.")
        return False
    else:
        print("⚠️  Unexpected results. Please investigate further.")
        return False

if __name__ == "__main__":
    try:
        success = test_batch_generation()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
