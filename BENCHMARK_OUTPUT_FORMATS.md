# Benchmark Output Format Documentation

**Date:** 2026-07-13  
**Purpose:** Document output format structure for all benchmarks  
**Base Directory:** `eval_results/`

---

## Directory Structure

```
eval_results/
├── ruler/                          # RULER benchmark
│   └── {model_name}/              # e.g., Ornith-1.0-35B
│       ├── {timestamp}/           # e.g., 20260713_133902
│       │   ├── {task}_results.json
│       │   └── benchmark_metadata.txt
│       └── {timestamp}/
│           ├── {task}_results.json
│           └── benchmark_metadata.txt
│
├── helmet/                         # HELMET benchmark
│   └── {model_name}/
│       ├── {task}/                # e.g., cite, longqa
│       │   ├── {task}_results.json
│       │   ├── {task}_results.json.score
│       │   └── benchmark_metadata.txt
│       └── {task}/
│           └── ...
│
├── bfcl_v4/                        # BFCL V4 benchmark
│   └── {model_name}/
│       ├── {task}/                # e.g., simple_python, parallel
│       │   ├── BFCL_v4_{task}_result.json
│       │   └── benchmark_metadata.txt
│       └── {task}/
│           └── ...
│
├── mmlu_pro/                       # MMLU-Pro benchmark
│   └── {model_name}/
│       └── {prompt_type}/         # e.g., 5shot, 0shot
│           ├── model_outputs.zip
│           └── benchmark_metadata.txt
│
└── gpqa/                           # GPQA benchmark
    └── {model_name}/
        └── {prompt_type}/         # e.g., zero_shot, chain_of_thought
            ├── {prompt_type}_results.csv
            └── benchmark_metadata.txt
```

**Conventions:**
- `eval_results/{benchmark}/{model_name}/{task_or_timestamp}/`
- Each run has either a timestamp folder (RULER) or task folder (HELMET, BFCL, MMLU-Pro, GPQA)
- Every folder contains `benchmark_metadata.txt` with full configuration details
- All benchmarks use vLLM endpoint `http://ds-poc-debian-core-04.prd.adl.internal:4100/v1`

---

## 1. RULER (lm-eval framework)

### Output Location
```
eval_results/ruler/{model_name}/{timestamp}/{task}_results.json
```

### Format Structure
```json
{
  "results": {
    "ruler_qa_squad": {
      "name": "ruler_qa_squad",
      "alias": "ruler_qa_squad",
      "sample_len": 3,
      "4096,none": 0.5833333333333334,
      "4096_stderr,none": "N/A"
    }
  },
  "configs": {
    "ruler_qa_squad": {
      "task": "ruler_qa_squad",
      "output_type": "generate_until",
      "generation_kwargs": {
        "do_sample": false,
        "temperature": 0.0,
        "max_gen_toks": 32,
        "until": []
      },
      "num_fewshot": 0,
      "metadata": {
        "version": 1.0,
        "base_url": "http://ds-poc-debian-core-04.prd.adl.internal:4100/v1/completions",
        "model": "{model_name}",
        "tokenizer_backend": null
      }
    }
  },
  "versions": {
    "ruler_qa_squad": 1.0
  },
  "n-shot": {
    "ruler_qa_squad": 0
  },
  "higher_is_better": {
    "ruler_qa_squad": {
      "4096": true,
      "8192": true,
      "16384": true,
      "32768": true,
      "65536": true,
      "131072": true
    }
  },
  "samples": [
    {
      "doc_id": 0,
      "doc": {
        "index": 0,
        "input": "...",
        "outputs": ["France"],
        "length": 3669,
        "max_length": 4096,
        "gen_prefix": "Answer:"
      },
      "target": ["France"],
      "resps": [["\n\n<think>\n..."]],
      "metrics": ["4096"],
      "4096": 0.0
    }
  ],
  "config": {
    "model": "openai-completions",
    "model_args": "base_url=...,model={model_name}",
    "batch_size": "auto",
    "limit": 3,
    "random_seed": 0
  }
}
```

### Key Metrics Extraction
- **Task:** `results.{task_name}.{length},none` (e.g., `results.ruler_qa_squad.4096,none`)
- **Lengths:** 4096, 8192, 16384, 32768, 65536, 131072
- **Metric Type:** Accuracy (string match)

### MLflow Logging
```python
# Params
mlflow.log_params({
    "benchmark": "ruler",
    "task": "ruler_qa_squad",
    "model": "{model_name}",
    "temperature": 0.0,
    "max_gen_toks": 32,
    "num_fewshot": 0
})

# Metrics
accuracy_4096 = results["results"]["ruler_qa_squad"]["4096,none"]
mlflow.log_metric("accuracy_4096", accuracy_4096)

# Artifacts
mlflow.log_artifact("eval_results/ruler/{model_name}/{timestamp}/{task}_results.json")
mlflow.log_artifact("eval_results/ruler/{model_name}/{timestamp}/benchmark_metadata.txt")
```

### Metadata File: benchmark_metadata.txt
```
========================================
BENCHMARK METADATA
========================================

Benchmark: RULER
Task: ruler_qa_squad
Model: {model_name}
Timestamp: {timestamp}

========================================
CONFIGURATION
========================================

Model Type: openai-completions
vLLM Endpoint: http://ds-poc-debian-core-04.prd.adl.internal:4100/v1/completions
API Key: <VLLM_API_KEY from .env.local> (from .env.local)

Generation Parameters:
  - temperature: 0.0
  - max_gen_toks: 32
  - do_sample: false
  - until: []

Evaluation Parameters:
  - num_fewshot: 0
  - limit: 3
  - batch_size: 1 (auto not supported for API models)
  - random_seed: 0

========================================
RESULTS SUMMARY
========================================

Task: ruler_qa_squad
  - sample_len: 3
  - accuracy@4096: 0.5833 (58.33%)
  - higher_is_better: true

========================================
ENVIRONMENT
========================================

Python: 3.11
lm-eval version: 0.4.12
Transformers version: 5.13.1
PyTorch version: 2.11.0+cu130

OS: Debian GNU/Linux 12 (bookworm)
CPU: AMD EPYC 7B13 (32 cores)

========================================
NOTES
========================================

- NCCL library updated from 2.21.5 to 2.30.7
- Tokenizer bug fixed (removed @cache decorator)
- API key passed via OPENAI_API_KEY environment variable
```

---

## 2. HELMET

### Output Location
```
eval_results/helmet/{model_name}/{task}/{task}_results.json
```

### Format Structure

**{task}_results.json (Detailed):**
```json
{
  "results": [
    {
      "id": 0,
      "input": "...",
      "output": "...",
      "target": "...",
      "metrics": {
        "em": 1.0,
        "f1": 0.95
      },
      "input_len": 3500,
      "output_len": 45
    }
  ],
  "config": {
    "task": "cite",
    "model": "{model_name}",
    "input_max_length": 131072
  }
}
```

**{task}_results.json.score (Aggregated):**
```json
{
  "task": "cite",
  "model": "{model_name}",
  "metrics": {
    "em": 0.75,
    "f1": 0.82,
    "citation_accuracy": 0.68
  },
  "num_samples": 100,
  "avg_input_len": 45000,
  "avg_output_len": 120
}
```

### Available Tasks
- `cite` - ALCE Citation (ASQA, QAMPARI)
- `longqa` - Long QA (NarrativeQA, QASPER, ELI5, QFSum)
- `summ` - Summarization (MultiLexSum, QASPER, ELI5)
- `icl` - In-Context Learning (2000MultiWOZ, CLUTRR, bAbI)
- `rag` - RAG (PopQA, TriviaQA, HotpotQA)
- `rerank` - Passage Re-ranking (MS MARCO)
- `recall` - Recall (Needle variants)
- `niah` - Needle In A Haystack

### Metadata File: benchmark_metadata.txt
```
========================================
BENCHMARK METADATA
========================================

Benchmark: HELMET
Task: cite
Model: {model_name}
Timestamp: {timestamp}

========================================
CONFIGURATION
========================================

Model: {model_name}
vLLM Endpoint: http://ds-poc-debian-core-04.prd.adl.internal:4100/v1/chat/completions
Task: cite
Input Max Length: 131072

Generation Parameters:
  - temperature: 0.0
  - max_tokens: 4096
  - top_p: 1.0
  - use_chat_template: true

========================================
RESULTS SUMMARY
========================================

Task: cite
  - em: 0.75
  - f1: 0.82
  - citation_accuracy: 0.68
  - num_samples: 100

========================================
ENVIRONMENT
========================================

Python: 3.11
PyTorch version: 2.11.0+cu130

OS: Debian GNU/Linux 12 (bookworm)
```

### MLflow Logging
```python
# Params
mlflow.log_params({
    "benchmark": "helmet",
    "task": "cite",
    "model": "{model_name}",
    "input_max_length": 131072,
    "use_chat_template": true
})

# Metrics (from .json.score file)
with open(f"eval_results/helmet/{model_name}/{task}/{task}_results.json.score") as f:
    scores = json.load(f)
    for metric, value in scores["metrics"].items():
        mlflow.log_metric(f"{task}_{metric}", value)

# Artifacts
mlflow.log_artifact(f"eval_results/helmet/{model_name}/{task}/{task}_results.json")
mlflow.log_artifact(f"eval_results/helmet/{model_name}/{task}/{task}_results.json.score")
mlflow.log_artifact(f"eval_results/helmet/{model_name}/{task}/benchmark_metadata.txt")
```

---

## 3. BFCL V4 (Berkeley Function Calling Leaderboard)

### Output Location
```
eval_results/bfcl_v4/{model_name}/{task}/BFCL_v4_{task}_result.json
```

### Format Structure

**BFCL_v4_{task}_result.json:**
```json
[
  {
    "id": "simple_python_0",
    "result": "{'get_weather': {'location': 'San Francisco', 'unit': 'celsius'}}",
    "inference_log": "..."
  },
  {
    "id": "simple_python_1",
    "result": "...",
    "inference_log": "..."
  }
]
```

### Test Categories
**Non-Live (AST-based):**
- `simple_python`, `simple_java`, `simple_javascript`
- `parallel`, `multiple`, `parallel_multiple`
- `irrelevance`

**Live (User-contributed):**
- `live_simple`, `live_multiple`, `live_parallel`, `live_parallel_multiple`
- `live_relevance`, `live_irrelevance`

**Multi-Turn:**
- `multi_turn_base`, `multi_turn_miss_func`, `multi_turn_miss_param`, `multi_turn_long_context`

**Agentic (V4):**
- `web_search_base`, `web_search_no_snippet`
- `memory_kv`, `memory_vector`, `memory_rec_sum`

**Format Sensitivity:**
- `format_sensitivity`

### Metadata File: benchmark_metadata.txt
```
========================================
BENCHMARK METADATA
========================================

Benchmark: BFCL V4
Task: simple_python
Model: {model_name}
Timestamp: {timestamp}

========================================
CONFIGURATION
========================================

Model: {model_name}
vLLM Endpoint: http://ds-poc-debian-core-04.prd.adl.internal:4100/v1/chat/completions
Task: simple_python
Skip Server Setup: true

Generation Parameters:
  - temperature: 0.001
  - max_tokens: 1024

========================================
ENVIRONMENT
========================================

Python: 3.11
PyTorch version: 2.11.0+cu130

OS: Debian GNU/Linux 12 (bookworm)
```

### MLflow Logging
```python
# Params
mlflow.log_params({
    "benchmark": "bfcl_v4",
    "model": "{model_name}",
    "task": "simple_python",
    "skip_server_setup": true,
    "temperature": 0.001
})

# Metrics from result JSON
with open(f"eval_results/bfcl_v4/{model_name}/{task}/BFCL_v4_{task}_result.json") as f:
    results = json.load(f)
    # Parse and calculate accuracy based on AST matching
    accuracy = calculate_accuracy(results)
    mlflow.log_metric("overall_accuracy", accuracy)

# Artifacts
mlflow.log_artifact(f"eval_results/bfcl_v4/{model_name}/{task}/BFCL_v4_{task}_result.json")
mlflow.log_artifact(f"eval_results/bfcl_v4/{model_name}/{task}/benchmark_metadata.txt")
```

---

## 4. MMLU-Pro

### Output Location
```
eval_results/mmlu_pro/{model_name}/{prompt_type}/model_outputs.zip
```

### Format Structure
ZIP file containing evaluation results per domain.

**Typical Structure:**
```
model_outputs_{model}_{shots}shots/
├── all/
│   ├── Biology.json
│   ├── Business.json
│   ├── Chemistry.json
│   ├── Computer Science.json
│   ├── Economics.json
│   ├── Engineering.json
│   ├── Health.json
│   ├── History.json
│   ├── Law.json
│   ├── Math.json
│   ├── Philosophy.json
│   ├── Physics.json
│   ├── Psychology.json
│   └── Others.json
└── CoT/
    ├── Biology.json
    └── ...
```

**Per-domain JSON:**
```json
{
  "domain": "Biology",
  "total_questions": 500,
  "correct": 320,
  "accuracy": 0.64,
  "results": [
    {
      "id": 0,
      "question": "...",
      "correct_answer": "B",
      "model_answer": "B",
      "is_correct": true
    }
  ]
}
```

### Domains (14 total)
Biology, Business, Chemistry, Computer Science, Economics, Engineering, Health, History, Law, Math, Philosophy, Physics, Psychology, Others

### Metadata File: benchmark_metadata.txt
```
========================================
BENCHMARK METADATA
========================================

Benchmark: MMLU-Pro
Model: {model_name}
Prompt Type: {prompt_type} (e.g., 5shot, 0shot)
Timestamp: {timestamp}

========================================
CONFIGURATION
========================================

Model: {model_name}
vLLM Endpoint: http://ds-poc-debian-core-04.prd.adl.internal:4100/v1/chat/completions
Prompt Type: {prompt_type}
Num Workers: 8

Generation Parameters:
  - temperature: 0.0
  - max_tokens: 1024
  - use_chat_template: true

========================================
ENVIRONMENT
========================================

Python: 3.11
PyTorch version: 2.11.0+cu130

OS: Debian GNU/Linux 12 (bookworm)
```

### MLflow Logging
```python
# Params
mlflow.log_params({
    "benchmark": "mmlu_pro",
    "model": "{model_name}",
    "prompt_type": "{prompt_type}",
    "num_workers": 8
})

# Unzip and parse results
import zipfile
import glob

zip_file = f"eval_results/mmlu_pro/{model_name}/{prompt_type}/model_outputs.zip"
with zipfile.ZipFile(zip_file, 'r') as zip_ref:
    zip_ref.extractall("temp_mmlu_pro")

# Log accuracy per domain
all_domains = []
for domain_file in glob.glob("temp_mmlu_pro/all/*.json"):
    with open(domain_file) as f:
        data = json.load(f)
    domain = data["domain"]
    accuracy = data["accuracy"]
    mlflow.log_metric(f"mmlu_pro_{domain}_accuracy", accuracy)
    all_domains.append(data)

# Overall accuracy (average across domains)
overall_accuracy = sum(data["accuracy"] for data in all_domains) / len(all_domains)
mlflow.log_metric("mmlu_pro_overall_accuracy", overall_accuracy)

# Artifacts
mlflow.log_artifact(zip_file)
mlflow.log_artifact(f"eval_results/mmlu_pro/{model_name}/{prompt_type}/benchmark_metadata.txt")
```

---

## 5. GPQA

### Output Location
```
eval_results/gpqa/{model_name}/{prompt_type}/{prompt_type}_results.csv
```

### Format Structure
```csv
Question id,Question,Correct answer,Model answer,Correct,Model response
0,"You identified several new antigens...","tumor antigens are transported through the Golgi","tumor antigens are transported through the Golgi",True,"The correct answer is (D)..."
1,"We have a large ensemble of 10.000...","0.85","0.85",True,"To find the value of a..."
2,"Calculate the enthalpy...","-2.72 kcal","Couldn't find an answer choice!",False,"I'm sorry, but as an AI..."
```

**Columns:**
- `Question id` - Unique identifier
- `Question` - The question text
- `Correct answer` - Ground truth answer
- `Model answer` - Model's predicted answer
- `Correct` - Boolean (True/False) indicating if answer matches
- `Model response` - Full model response (may include reasoning)

### Prompt Types
- `zero_shot` - Direct answering
- `5_shot` - Few-shot with 5 examples
- `zero_shot_chain_of_thought` - CoT without examples
- `chain_of_thought` - CoT with examples
- `retrieval` - Using Bing search snippets
- `retrieval_content` - Using full webpage content

### Metadata File: benchmark_metadata.txt
```
========================================
BENCHMARK METADATA
========================================

Benchmark: GPQA
Model: {model_name}
Prompt Type: {prompt_type}
Timestamp: {timestamp}

========================================
CONFIGURATION
========================================

Model: {model_name}
vLLM Endpoint: http://ds-poc-debian-core-04.prd.adl.internal:4100/v1/chat/completions
Prompt Type: {prompt_type}
Data Filename: dataset/gpqa_main.csv

Generation Parameters:
  - temperature: 0.0
  - max_tokens: 1024
  - use_chat_template: true

========================================
RESULTS SUMMARY
========================================

Total Questions: 488
Correct Answers: 320
Accuracy: 0.6557 (65.57%)

========================================
ENVIRONMENT
========================================

Python: 3.11
PyTorch version: 2.11.0+cu130

OS: Debian GNU/Linux 12 (bookworm)
```

### MLflow Logging
```python
# Params
mlflow.log_params({
    "benchmark": "gpqa",
    "model": "{model_name}",
    "prompt_type": "{prompt_type}",
    "data_filename": "dataset/gpqa_main.csv"
})

# Parse CSV
import pandas as pd
df = pd.read_csv(f"eval_results/gpqa/{model_name}/{prompt_type}/{prompt_type}_results.csv")

# Calculate accuracy
accuracy = df["Correct"].mean()
mlflow.log_metric("gpqa_accuracy", accuracy)
mlflow.log_metric("gpqa_num_questions", len(df))
mlflow.log_metric("gpqa_correct_count", df["Correct"].sum())

# Artifacts
mlflow.log_artifact(f"eval_results/gpqa/{model_name}/{prompt_type}/{prompt_type}_results.csv")
mlflow.log_artifact(f"eval_results/gpqa/{model_name}/{prompt_type}/benchmark_metadata.txt")
```

---

## Unified MLflow Run Structure

### Run Naming Convention
```
{model_name}_{benchmark}_{timestamp}
```

**Examples:**
- `Ornith-1.0-35B_ruler_20260713_140000`
- `Ornith-1.0-35B_helmet_cite_20260713_140500`
- `Ornith-1.0-35B_bfcl_v4_simple_python_20260713_141000`
- `Ornith-1.0-35B_mmlu_pro_5shot_20260713_141500`
- `Ornith-1.0-35B_gpqa_zero_shot_20260713_142000`

### Standard Params
```python
mlflow.log_params({
    "model_name": "{model_name}",
    "vllm_endpoint": "http://ds-poc-debian-core-04.prd.adl.internal:4100/v1",
    "benchmark": "{benchmark_name}",
    "task": "{task_name}",  # For multi-task benchmarks
    "temperature": {temp},
    "max_tokens": {max_tokens},
    "timestamp": "{timestamp}"
})
```

### Standard Metrics by Benchmark

**RULER:**
- `accuracy_4096`, `accuracy_8192`, `accuracy_16384`, `accuracy_32768`, `accuracy_65536`, `accuracy_131072`

**HELMET:**
- `{task}_em`, `{task}_f1`, `{task}_citation_accuracy` (task-specific)

**BFCL V4:**
- `overall_accuracy`, `non_live_ast_accuracy`, `live_accuracy`, `multi_turn_accuracy`
- `live_simple_python_accuracy`, `live_parallel_accuracy`, etc.

**MMLU-Pro:**
- `mmlu_pro_{domain}_accuracy` (14 domains)
- `mmlu_pro_overall_accuracy`

**GPQA:**
- `gpqa_accuracy`, `gpqa_num_questions`, `gpqa_correct_count`

### Standard Artifacts
- Result JSON/CSV files
- Inference logs (if available)
- Configuration files
- benchmark_metadata.txt

---

## Next Steps for MLflow Pipeline

1. **Create MLflow logging script** that:
   - Reads benchmark results from standardized locations
   - Parses metrics based on benchmark type
   - Logs to MLflow with consistent naming
   - Saves artifacts for reproducibility

2. **Create comparison script** that:
   - Queries MLflow for all runs
   - Aggregates results across benchmarks
   - Generates comparison tables/charts

3. **Automate pipeline** that:
   - Runs benchmarks sequentially
   - Logs results immediately after each benchmark
   - Generates final comparison report