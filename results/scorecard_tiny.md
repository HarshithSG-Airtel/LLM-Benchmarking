# llmbench scorecard: suite `tiny`

Scores are 0-100. Composite/coding = weighted means over fields that ran (coverage shown). Benchmarks with status != ok are excluded from field scores.

| model | composite | coverage | coding | Coding: generation | Coding: agentic/edit | Tool use | Reasoning/math | Long context | Knowledge | Instruction following | Telco domain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.8-27b-nvfp4 | 79.2 | 80% | 68.8 | 50.0 | – | 100.0 | 83.3 | 100.0 | 100.0 | 100.0 | 66.7 |

## Benchmarks (headline metric, 95% CI, truncation, errors)

| model | livecodebench | bfcl_v4 | gpqa_diamond | aime | ruler_niah | mmlu_pro | ifeval | mm_telco | perf: out tok/s |
|---|---|---|---|---|---|---|---|---|---|
| qwen3.8-27b-nvfp4 | 50.0 [0.0–100.0] ⚠trunc 50.0% | 100.0 | 100.0 [100.0–100.0] | 66.7 [0.0–100.0] ⚠trunc 33.33% | 100.0 [100.0–100.0] | 100.0 [100.0–100.0] | 100.0 [100.0–100.0] | 66.7 [33.3–88.9] | 217 |

Runs: `20261213-161028_qwen3.8-27b-nvfp4_tiny`
