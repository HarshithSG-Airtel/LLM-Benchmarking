# Phase 2 stub — hidden-state capture (deferred by owner: no vLLM pause)

Goal: capture Qwen's raw hidden activations from the tapped prompts and dump
them for probe training.

Why deferred: the live vLLM owns ~83/96 GB of the only GPU. vLLM does not
export per-token hidden states, and a second Qwen copy won't fit alongside it.
Plan when wanted:
1. Stop vLLM (short window).
2. Run logged prompts (from data/tap_*.jsonl) through an instrumented copy of
   the same weights, with forward hooks on selected layers; downsampled,
   memory-aware dumps to data/acts/.
3. Restart vLLM.
The tap data + replay pipeline already exist, so only this capture pass is
missing.
