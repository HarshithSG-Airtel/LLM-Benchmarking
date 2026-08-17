# Chapter 25: The Cloud GPU Economy

---

## The Most Money in AI Is Hardware

Training a 35B model costs millions of dollars. Inference costs thousands of dollars per day. The hardware budget is the primary constraint in AI development. If you don't have enough GPUs, you can't train models, you can't serve them, and you can't benchmark them.

Our project uses a single A100 80GB GPU. It's enough for our workloads. But consider the scale: Meta trains Llama-3-70B on 1800 H100s for a month. The cost is tens of millions of dollars. The compute budget is the difference between a research project and an industry leader.

---

## Cloud GPU Pricing

| Provider | GPU | On-Demand | Spot | Notes |
|----------|-----|-----------|------|-------|
| AWS | A100 80GB | ~$3/hr | ~$0.9/hr | P4d instance |
| AWS | H100 SXM | ~$5.5/hr | ~$2.2/hr | P5 instance |
| GCP | A100 80GB | ~$2.7/hr | ~$0.8/hr | A100-highmem-80 |
| GCP | H100 | ~$4/hr | ~$1.5/hr | a3-highgpu-1g |
| Lambda Labs | A100 | ~$1.3/hr | N/A | Simple pricing, limited availability |
| RunPod | A100 | ~$1.8/hr | ~$1/hr | Community cloud |

The pricing varies by demand. GPU shortages (ongoing in 2024-2026) drive prices up. When NVIDIA runs out of H100s, spot prices spike. Our vLLM server runs on-premise, so we're insulated from cloud pricing volatility.

---

## On-Demand vs Spot vs Reserved

**On-Demand:** Pay per hour. No commitment. Reliable availability. Most expensive.

**Spot:** Bidding on unused capacity. Cheap — up to 80% discount. But the cloud provider can reclaim the instance with 2-minute notice. Good for checkpoint-based training (save state, recover from spot termination).

**Reserved:** Commit to 1-3 years. 40-60% discount. Requires long-term planning. Best for steady workloads.

Our project uses on-premise hardware, which is effectively "reserved" with no monthly commitment. The hardware is already purchased and owned. The marginal cost of running a benchmark is electricity and GPU wear. Near-zero for our scale.

---

## Per-Token API Pricing

| Provider | Model | Input (per 1M tokens) | Output (per 1M tokens) |
|----------|-------|----------------------|----------------------|
| OpenAI | GPT-4o | $2.50 | $10 |
| OpenAI | GPT-4o-mini | $0.15 | $0.60 |
| Together AI | Llama-3-70B | ~$0.90 | ~$0.90 |
| Azure | GPT-4 | $30 | $60 |
| Anthropic | Claude 3.5 | $3 | $15 |

Per-token pricing makes inference cheap at small scale and expensive at large scale. For our 8-sample HELMET run, the cost is negligible ($0.001). For 10M tokens/day of inference, the cost is $25-$600/day depending on the model.

This is why quantization matters (Chapter 14): FP8 and INT4 models process more tokens per GPU per second, reducing the per-token cost. Quantization is not just a technical optimization — it's an economic one.

---

## Our Setup Costs

Our HELMET benchmark run cost (estimated):
- 34GB dataset download: negligible (already on-premise)
- vLLM server: running continuously, marginal cost: electricity (~$0.05/hr for GPU power)
- HELMET 8-task suite: 30-60 minutes of server time
- Total per run: ~$0.05 (electricity only, no cloud GPU costs)

Compare to running the same on AWS:
- A100 80GB on-demand: $3/hr × 1.5hr = $4.50
- Or with spot: $0.9/hr × 1.5hr = $1.35

Our on-premise setup costs 90% less. At our scale, the savings are modest. At Meta's scale, on-premise vs cloud is millions per month.

---

**📊 Real-World Numbers — Cloud GPU Pricing 2026**

Current pricing for H100 80GB (the GPU that matters for AI):
- AWS p5.48xlarge (8 H100s): $54.15/hr (~$6.77/H100/hr)
- GCP a3-megagpu-8g (8 H100s): $47/hr (~$5.88/H100/hr)
- Lambda H100: $4.60/hr
- RunPod H100: $3.69/hr

**The H100 premium:** H100 costs ~2× more than A100 but delivers ~2× throughput for BF16 and ~4× throughput for FP8 (Chapter 14). If your workload is FP8-heavy (like inference with kv-cache), H100 is more cost-effective than A100.

---

**📡 Industry Pulse — The GPU Shortage of 2024-2026**

Every GPU provider has been out of stock. NVIDIA can't make H100s fast enough. TSMC (the fabricator) has capacity constraints. AWS has backlogs. Google has waitlists. Startups are building on whatever GPUs they can find.

The bottleneck is TSMC's advanced node capacity. H100 chips are built on TSMC's 4NP process. Every major GPU maker (NVIDIA, AMD, Apple, custom ICs) shares TSMC's capacity. The competition for silicon is fierce.

For our project, the shortage doesn't matter — we have an on-premise A100. But for the industry, the shortage means higher costs, slower progress, and increased consolidation. Only companies that can command GPU capacity can train large models. The GPU shortage is a moat.

---

**🔮 Future Speculation — Will On-Prem GPUs Make Sense Again?**

In the early days of cloud computing, companies moved data centers to the cloud. AWS, GCP, and Azure offered economies of scale you couldn't match in-house. The trend continued for decades.

But GPUs are changing the equation. A single A100 costs $15K-$20K. A rack of 8 A100s costs $160K. The monthly cloud cost for 8 A100s is $18K-$38K/month. The payback period for on-premise A100s is 10-15 months. After that, on-premise is cheaper.

Companies that run inference 24/7 are moving GPUs on-premise. The cloud is great for variable workloads. On-premise is great for steady-state workloads. The trend is toward hybrid: cloud for experimentation, on-premise for production.

Our project is fully on-premise. The vLLM server runs continuously. The benchmark runs use the same hardware. No cloud costs, no API fees, no rate limits. It's the simplest setup for a team that runs steady inference workloads.

---

## What Comes Next

Chapter 26 is the final chapter of Book III — the open-source vs proprietary divide, the licensing wars, and why the benchmark ecosystem exists at all. Then Book IV begins with the transformer revolution.

---

## References

- AWS pricing — aws.amazon.com/ec2/instance-types/p4
- GCP pricing — cloud.google.com/compute/gpus
- Lambda pricing — lambdalabs.com/service/gpu-cloud
- OpenAI pricing — openai.com/pricing
- Together AI pricing — docs.together.ai
- SESSION_CONTEXT.md — our benchmark setup and configuration
- VLLM_Hosting_Commands.md — server configuration
- Chapter 14 — quantization as cost-reduction strategy
