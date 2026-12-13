# qwen_mind/kd: distillation you can benchmark

## Why this exists (review of the original MindTwin experiment, 2026-12-13)
The original design had several flaws.
- **No distillation signal (critical).** The KL loss was `.item()`'d, so it had no gradient. Only 0.5 × CE on sampled tokens ever trained. *Fixed in `twin/train.py`; the same loss is used here.*
- **Wrong KD target.** Teacher probabilities were renormalised and the tail mass added on top (sum = 1 + m_out). The logged "KL" was a cross-entropy, labelled with the reverse direction. *Fixed: true forward KL(teacher‖student) over top-k + tail, verified against brute force.*
- **Student context ≠ teacher context.**
  - It used the last 2,048 targets after a prompt-only context.
  - Tokens that didn't re-encode cleanly were dropped.
  - Prompts were left-truncated, so the system prompt and tools were lost.
  - `aligned` was forced to True.

  *Fixed: replay uses vLLM's exact `prompt_token_ids` and `token_id:N` logprobs. A record with any hole is skipped and counted, never patched.*
- **Broken RoPE.** The sign was wrong, so it wasn't a rotation. *Fixed. Old checkpoints are refused.*
- **Tiny offline dataset.** `--offline` re-read the same first 32 records forever. *Fixed: shuffled epochs over all records.*
- **Tap problems.**
  - It wasn't fail-open: malformed bodies were forwarded as `{}`, and a down upstream caused a 500.
  - It blocked the event loop on 1 MB log writes.
  - It leaked injected logprobs to OpenCode.

  *Fixed in `tap/server.py`.*
- **Design.** A random-init 177M model (72% of it embeddings) trained on about 5M tokens can't learn much. The readout heads predicted labels derived from their own inputs. *Replaced by this directory:* a **pretrained student that shares the teacher's tokenizer**, saved in HF format, served by vLLM, and scored with the same llmbench suite.

## Student choice
`Qwen/Qwen3.5-0.8B` (default; 1.75 GB) or `Qwen/Qwen3.5-2B`. I verified on 2026-12-13 that both share the teacher's text tokenizer: the 248,044 base vocab and merges are identical. The teacher additionally has 7 audio/TTS special tokens, which never occur in text.
(Qwen3-0.6B/1.7B use a different 151,936-token vocab and can't be used.)
In a 3-prompt smoke test, the untrained 0.8B already matched the teacher's top-1 token 81% of the time (KL 0.37). The old random-init twin's best held-out result was 4%.

## Pipeline
```bash
cd qwen_mind
# 1. teacher data from the live vLLM (exact ids + top-20 logprobs; drops prompts overlapping LiveCodeBench)
python -m kd.gen_teacher_data --n 5000 --out /mnt/tmp/qwen_mind/kd_data/teacher.jsonl   # add --thinking for traces
#    (live OpenCode traffic via the tap is also usable: tap records have the same format)
# 2. train (needs ~14 GB GPU: stop the teacher or restart it with --gpu-memory-utilization 0.70 first)
python -m kd.train_student --data /mnt/tmp/qwen_mind/kd_data/teacher.jsonl --out /mnt/tmp/qwen_mind/students/run1
# 3. benchmark base vs distilled student vs teacher with the SAME suite
kd/serve_student.sh Qwen/Qwen3.5-0.8B qwen3.5-0.8b-base     # then: scripts/llmbench run --model qwen3.5-0.8b-base --suite core
kd/serve_student.sh /mnt/tmp/qwen_mind/students/run1/final  # then: scripts/llmbench run --model qwen-mind-student --suite core
scripts/llmbench compare qwen3.5-0.8b-base qwen-mind-student  # distillation gain, with paired CIs
```
`train_student` logs held-out KL and top-1 agreement. The held-out set is the last 5% of prompts, never trained on. Step 0 is the untrained student, so the learning curve starts from a real baseline.

**Storage:** data, checkpoints and the HF cache go under `/mnt/tmp/qwen_mind`, which is **wiped on reboot**. Teacher data can be regenerated with step 1. Copy any `final/` checkpoint you want to keep somewhere durable.
