#!/usr/bin/env python3
"""
Test single sample with vLLM server to debug HELMET issue.
"""

import json
import os
import sys
from openai import OpenAI

# Load API key
with open('/home/B0336827/GitWork/LLM-Benchmarking/.env.local') as f:
    for line in f:
        if line.startswith('VLLM_API_KEY='):
            API_KEY = line.strip().split('=')[1]
            break

API_URL = "http://ds-poc-debian-core-04.prd.adl.internal:4100/v1"
MODEL = "Ornith-1.0-35B"

client = OpenAI(
    base_url=API_URL,
    api_key=API_KEY,
)

# Test prompt
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 2+2?"}
]

print(f"Testing vLLM server at {API_URL}")
print(f"Model: {MODEL}")
print(f"API Key: {API_KEY[:20]}...")
print()

try:
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=100,
        temperature=0.7,
    )
    
    print("=== RAW RESPONSE ===")
    print(f"Model: {response.model}")
    print(f"Choices: {len(response.choices)}")
    
    if len(response.choices) > 0:
        choice = response.choices[0]
        print(f"\nFirst Choice:")
        print(f"  Index: {choice.index}")
        print(f"  Finish reason: {choice.finish_reason}")
        print(f"  Message:")
        print(f"    Role: {choice.message.role}")
        print(f"    Content: {repr(choice.message.content)}")
        print(f"    Refusal: {choice.message.refusal}")
        
        if hasattr(choice.message, 'tool_calls'):
            print(f"    Tool calls: {choice.message.tool_calls}")
        
        print(f"\nUsage:")
        print(f"  Prompt tokens: {response.usage.prompt_tokens}")
        print(f"  Completion tokens: {response.usage.completion_tokens}")
        print(f"  Total tokens: {response.usage.total_tokens}")
    else:
        print("No choices returned!")
        
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()