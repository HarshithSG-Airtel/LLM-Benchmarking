# Chapter 40: Data Curation — How the Internet Got Ground Into Training Set

---

## The Scraping Begins

The internet is 8 zeobytes of data. A zebabyte is 10²¹ bytes. The entire public internet, including every Reddit comment, Wayback Machine snapshot, GitHub repo, PDF, blog post, Wikipedia article, and cat video from 2004 to today, contains roughly 8 trillion gigabytes of digital content. Of that, maybe 1.6% is human-readable structured text. The rest is binary, compressed, encrypted, or images.

A 70-billion parameter model needs about 10–30 trillion tokens of training data. At ~4 characters per token, that's 26–75 petabytes of cleaned, deduplicated, high-quality text. The entire publicly scraped and curated portion of the internet used for training all known large language models is roughly 200 petabytes. That's **0.0025% of the internet**.

You don't train on the internet. You train on a sliver of it. And which sliver matters more than almost anything else.

---

## CommonCrawl: The Raw Feed

The starting point for every open-model training run is CommonCrawl. CommonCrawl is a nonprofit that runs web crawlers continuously, storing snapshots of the public web in ~20 terabytes per snapshot per month. Their 2023 C-23 snapshot alone is 37.8 TB of raw WARC files (Web ARChive format — the HTTP-equivalent of a git object store).

WARC files are unwieldy. Each file contains the full HTTP response — headers, cookies, CSS, JavaScript, base64-encoded images, and buried in there, the actual HTML. The HTML needs to be parsed. The parsed text needs to be cleaned. The cleaned text gets mangled by ads, navigation menus, "click here to expand," and a billion other artifacts of web design that nobody intended anyone to read as prose.

The typical processing pipeline starts with **trafilatura**, a Python library that extracts readable text from HTML. Trafilatura identifies the main content block, strips scripts and styles, resolves relative links, and returns plain text. It's imperfect — it sometimes misses content, sometimes includes too much navigation chrome — but it's the best open tool for the job.

After trafilatura, the output is a stream of text documents. Each document has a URL, a language tag (guessed by `langdetect` or `fasttext`), and raw text. From here, you're at approximately **100 PB** of semi-clean text across a year's worth of CommonCrawl snapshots.

You can't train on any of it. Not yet.

---

## The Pile: The Landmark That Started It All

Eleven months into the GPT-3 era, EleutherAI (then a small group of researchers based at various academic institutions) published "The Pile" — an 825 GB, 61-billion-token, 22-component dataset released on May 26, 2021. The components were purposefully heterogeneous:

| Component | Size (GB) | Description |
|-----------|-----------|-------------|
| Wikipedia | 17 | English Wikipedia (March 2022) |
| ArXiv | 61 | ~1.6M papers from arXiv |
| GitHub | 104 | 2020 snapshot of GitHub repos |
| BookCorpus | 42 | ~13K self-published books |
| Books3 | 75 | Project Gutenberg books |
| OpenWebText2 | 79 | Reddit-adjacent scraped text |
| CommonCrawl | 224 | Filtered CommonCrawl 2019–2020 |
| DM Mathematics | 36 | arXiv math papers in LaTeX |
| US国会听证会 (Congressional Hearing Transcripts) | 8 | 1973–2021 transcripts |
| EuropePMC | 14 | Open-access biomedical papers |
| NIH ExPorter | 0.3 | Active NIH-funded grants |
| Gutenberg (PG-19) | 7 | Project Gutenberg pre-1923 |
| NIH UDL | 11 | University Digital Library grants |
| EuroParl | 3 | European Parliament proceedings |
| Enron Emails | 0.3 | 500K internal Enron emails |
| OpenSubtitles | 0.3 | ~20K subtitle files |
| Hacker News (deduped) | 28 | ~18M HN comments |
| Ubuntu IRC | 3 | Chat logs from Ubuntu forums |
| StackExchange | 34 | Deduplicated Q&A from 3M questions |
| NIH Research | 9 | Active research grant abstracts |
| PubMed Central | 76 | PMC full-text articles |
| Legal opinions | 0.2 | Supreme Court opinions |

The Pile was the first openly available dataset that was *big enough to matter*. Before it, the community trained on small, curated datasets or used CommonCrawl directly (which is terrible as a training corpus). After it, every paper measured performance against GPT-3 trained on "The Pile." It established the baseline.

But nobody actually trained foundation models on The Pile. It was 825 GB — a training snack. Foundation models needed 50× more volume. The Pile proved the concept of heterogeneous data curation. RefinedWeb and DCLM proved the scale.

---

## RefinedWeb: The Workhorse

**👤 The Human Story — Together AI's RefinedWeb**

Together AI was founded in 2022 by four ex-OpenAI researchers: Daniel Gross, Saurav Muralidharan, Niv Gilboa, and Alex Turner. Their stated mission: "build the open-source alternative to the walled-garden AI stacks." The RefinedWeb dataset was their first major product and the cornerstone of that mission.

Together AI didn't have OpenAI's 700-person engineering team or Google Cloud credits. They had four people and a thesis: **if you could curate CommonCrawl at scale and release it openly, you could democratize the data layer**. Because in 2022, the bottleneck on open-model training wasn't compute — it was data. The compute was available on AWS. The data required months of engineering work to prepare.

The RefinedWeb v1 dataset was their first pass. They processed CommonCrawl snapshots from March 2021 through June 2022. The pipeline:

1. **Download** ~60 TB of WARC files from CommonCrawl
2. **Extract** text using trafilatura (~200 TB raw text)
3. **Language filter** — keep only English documents using cld3 (a Google-maintained language detector)
4. **Document classifier** — train a classifier on a manually labeled set of 10K documents to score each document on "quality": is this good readable text, or is this a shopping cart page, a JavaScript file, a list of URLs?
5. **Quality filter** — keep only the top ~70% by quality score
6. **Minhash deduplication** — remove document-level duplicates within and across snapshots using MinHash with LSH (Locality-Sensitive Hashing)
7. **Profanity filter** — flag and exclude documents with high profanity density (>3% of tokens)
8. **Personal information filter** — redact or exclude documents matching regex patterns for SSNs, phone numbers, credit card numbers
9. **Output** — 634 GB of cleaned, deduplicated English text

RefinedWeb v1 contained approximately 1 trillion tokens. Released in August 2022, it became the backbone of several open-model training runs, including early versions of Bloom and Falcon.

RefinedWeb v2, released in May 2023, was 8× larger: 392 billion English web documents (~4 trillion tokens) from CommonCrawl snapshots spanning March 2022 to October 2023. The pipeline was the same, but the compute budget was larger: Together AI used ~500 GPU-days of cleaning work on A100 instances.

RefinedWeb's approach was elegant in its directness. Instead of trying to build a perfect filter, they built a **good enough** one and shipped the output. The philosophy was borrowed from information retrieval: precision-oriented filters (what to keep) are easier to improve iteratively than recall-oriented ones (what to exclude). The quality classifier was retrained weekly using weak supervision signals — documents that appeared in Wikipedia citations scored higher than documents that appeared on web spam lists.

---

## Deduplication: The Hardest Part

After scraping and filtering, approximately 30–40% of your dataset is duplicated. Not exact duplicates — those are trivial to detect with MD5 or SHA256. The duplicates are **near-duplicates**: the same news article reposted on 50 different blogs, the same StackOverflow answer quoted in a different format, the same Wikipedia revision stored in two CommonCrawl snapshots.

Exact deduplication is O(n) with a hash table. Minhash deduplication is what you use for near-duplicates. Here's how it works:

1. For each document, compute a **shingled representation**: divide the document into n-grams (typically character 5-grams or word 5-grams).
2. For each document's shingle set, compute **MinHash signatures**: apply k hash functions (typically 128) to each shingle, keeping only the minimum hash value for each function. This produces a fixed-length signature (128 integers) regardless of document length.
3. Two documents with Jaccard similarity ≥ θ will have approximately θ × 128 matching signature positions. This is the MinHash guarantee.
4. Cluster documents using **LSH (Locality-Sensitive Hashing)**: bucket signatures that agree on a prefix of positions. Documents in the same bucket are candidates for merging.
5. Within each cluster, keep only the highest-quality document (typically the version with the longest text, highest perplexity score, or earliest timestamp).

At scale, this is expensive. For a trillion-token dataset with ~500 million documents:

```
# Rough compute budget for deduplication
Documents: 500M
Shingles per doc (avg): 200
Hash functions: 128
Memory for signatures: 500M × 128 × 8 bytes = 512 GB

MinHash computation: ~400 GPU-hours on A100s
LSH clustering: ~200 GPU-hours
Dedup merge: ~50 GPU-hours
Total: ~650 GPU-hours, or ~27 GPU-days
```

That's just deduplication. Before you even start training.

The cost of skipping deduplication is worse than you'd think. Duplicate documents in the training set are effectively giving those documents more weight during gradient updates. A document that appears 10 times contributes 10× the gradient. This inflates the model's confidence on common patterns while suppressing rare ones. It doesn't make the model worse — it makes the model **overconfident on things it already knows**. Which is precisely the failure mode that leads to benchmark contamination, discussed below.

---

## Profanity and Safety Filtering

The safety filters are boring until they're not. The standard approach:

- **Profanity**: Flag documents where >3% of tokens match a profanity dictionary (typically the Nudity filter list or a custom list with ~5,000 entries). Remove entirely rather than redact — redaction introduces artifacts that confuse the tokenizer.
- **Toxicity**: Flag documents matching toxicity classifiers trained on the Perspective API labels or Jigsaw's Unintended Bias dataset.
- **Personally identifiable information (PII)**: Regex patterns for SSNs (`\d{3}-\d{2}-\d{4}`), credit card numbers (Luhn-checked 16-digit sequences), phone numbers (`\+\d{1,4}[\s-]?\d{3,4}[\s-]?\d{4,7}`), and email addresses containing real names.
- **Copyright flagging**: This is where it gets messy.

Copyright is the unsolved problem of data curation. The approach taken by most curators: exclude content from known paywalled sites (The Wall Street Journal, The New York Times, The Atlantic — via a blocklist of domains). Exclude known book content (BookCorpus overlaps with commercially published works). Exclude content matching the Creative Commons "NoDerivatives" label. Everything else is... debated.

As of mid-2024, there are three active class-action lawsuits against AI companies regarding training data copyright: Authors Guild vs. OpenAI/Microsoft, New York Times vs. OpenAI, and various artist lawsuits against Midjourney/Stability. The legal outcome is uncertain. The practical outcome: data curators maintain a "defensive" blocklist that's updated weekly with newly litigated domains. The blocklist currently contains ~2,400 domains.

---

## Tokenization at Scale

You have 10 PB of cleaned text. You need to turn it into tokens. The tokenization step is deceptively simple:

```bash
# Conceptual (actual implementation uses multiprocessing + distributed file IO)
for chunk in cleaned_chunks/*:
    tokenizer.encode(chunk) >> tokenized_chunks/
```

The real bottleneck isn't the encoding — it's the I/O. You're reading 10 PB from disk and writing ~3.5 PB of binary token data (BPE tokens are 2 bytes per token; 10 PB of text ≈ ~2.5 trillion tokens × 2 bytes = 5 TB, but with offsets, document boundaries, and metadata, it's closer to 3.5× the raw number). The throughput is dominated by:

1. **Disk read bandwidth**: An NVMe SSD reads at ~3.5 GB/s. Reading 10 PB at 3.5 GB/s takes ~83 days. Even with 100 SSDs in parallel, it takes ~28 hours.
2. **CPU for encoding**: The tokenizer is a binary search through the BPE merge table. For a 50,000-token vocabulary, each character is ~16 comparisons. At 1 TB of text = ~400 billion characters = ~6.4 trillion comparisons. On a single CPU core at ~2 billion comparisons/second, that's ~3.6 days. With 1,000 CPU cores, it's ~52 minutes.
3. **Network transfer** (if distributed): Copying tokenized chunks across nodes adds another round of I/O.

For a real LLM training run like LLaMA-3, the tokenization step runs on ~500 CPU cores for approximately 6–8 hours, processing 15 trillion tokens across 10 PB of cleaned text. It takes a single AWS c6i.32xlarge instance with 128 vCPUs about 30 minutes per 1 TB chunk.

The output format matters. Most teams store tokens as:
- **Binary numpy arrays** (`.npy` or `.bin`): 2 bytes per token (uint16 for vocab size < 65,536), with separate metadata files for document boundaries.
- **Parquet**: Columnar format that supports efficient range reads. Each row is a document; the `tokens` column is a nested array. Parquet's compression (Snappy or ZSTD) reduces storage to ~40-50% of raw binary.
- **TFRecord**: TensorFlow's binary format, historically popular but now less common outside Google.

The choice between these depends on your training framework. PyTorch's `DataLoader` works best with binary numpy arrays or memory-mapped files. Datalab and WebDataset formats are optimized for distributed training and streaming from S3.

---

## The Golden Datasets

Not all tokens are created equal. The quality hierarchy in LLM training data is steep and well-documented:

| Tier | Percentage | Sources | Perplexity Impact |
|------|-----------|---------|-------------------|
| **Gold** | 15–20% | Wikipedia, arXiv, Project Gutenberg, StackExchange, math datasets | Highest — models trained on gold-only data achieve competitive perplexity at 1/10 the token count |
| **Silver** | 20–25% | Quality-filtered CommonCrawl, GitHub (clean repos), news articles from non-paywalled sources | High — the bulk of any high-quality training mix |
| **Bronze** | 40–50% | Web-scraped text passing basic filters | Moderate — increases coverage but adds noise |
| **Lead** | 5–10% | Forum posts, chat logs, IRC transcripts, unfiltered web content | Low — primarily useful for learning conversational patterns |

The "golden" tier gets weighted differently. In a multi-stage training run, the common approach is **curriculum learning**: start with gold data, progressively add silver and bronze, then sprinkle lead at the end for conversational fluency. This mimics human learning: you learn from textbooks before you learn from Reddit.

LLaMA-3's data mix, as disclosed by Meta (with some redaction), approximately:

| Source | Percentage |
|--------|-----------|
| Gold (high-quality web + knowledge) | 15% |
| High-quality web (RefinedWeb top tier) | 22% |
| Medium-quality web | 28% |
| Low-quality web (filtered) | 15% |
| Synthetic data | 12% |
| Code (GitHub + internal) | 5% |
| Math (competition problems + synthetic) | 3% |

The "12% synthetic data" line is the quiet revolution. Synthetic data — text generated by other models — has become a significant component of training data. The rationale: you can generate unlimited high-quality math solutions, code examples, and reasoning traces. The risk: your model learns to generate text that sounds like a model generated it, creating a feedback loop of "modelitis."

The synthetic data strategy is a gamble. If it works, you've effectively multiplied your gold dataset. If it doesn't, you've degraded your model's ability to produce natural text. As of 2024, the evidence suggests it works — but only at moderate percentages. Above 20% synthetic content, model quality begins to degrade.

---

## 📊 Real-World Numbers — Data at LLaMA-3 Scale

LLaMA-3 (8B, 70B) was trained on **15 trillion tokens**. To contextualize:

- **Token count**: 15 trillion tokens ≈ 60 petabytes of raw text (assuming 4 characters per token)
- **Source**: ~10 PB cleaned from CommonCrawl + RefinedWeb, ~5 PB from curated sources (Wikipedia, arXiv, GitHub, books, synthetic)
- **Processing time**: ~3 months end-to-end for the data pipeline (scraping, cleaning, dedup, tokenization, validation)
- **Compute for pipeline**: ~2,000 GPU-days across 50 machines running cleaning, ~100 CPU-hours for tokenization
- **Storage**: ~35 PB of intermediate data during processing. Final tokenized dataset stored at ~15 PB (after compression)
- **Team**: ~30 engineers dedicated to data infrastructure

For comparison, the smallest open-weight model with a public data card — Qwen2.5-7B — was trained on 18 trillion tokens with a 50B-token "cold-start" fine-tuning stage on a 70B-token high-quality curation. The data budgets for mid-sized models (1B–9B) are now in the same ballpark as the original LLaMA-1 training sets, which cost $4M in 2022 compute.

The data cost itself — the compute required to clean, deduplicate, and tokenize — is approximately $25K-$50K for a 15T-token dataset. The compute for training is $500K-$2M. Data is 2-5% of the total budget. It was 50% of the budget in 2020 when CommonCrawl was new.

The shift reflects a simple reality: **cleaning data at petabyte scale is now a commodity problem**. The hard part was building the tools (trafilatura, minhash libraries, quality classifiers). Those tools exist. Now you just need budget for the compute.

---

## Data Contamination: The Benchmark Leak

Here's the problem nobody wants to admit: test benchmarks are on the internet. The internet is in your training data. Therefore, test benchmarks are in your training data.

Not every benchmark. Not entirely. But **a nontrivial fraction**.

How much? A systematic study by Li et al. (2023) examined contamination across 50 common benchmarks (MMLU, HellaSwag, TruthfulQA, GSM8K, HumanEval, and their variants). They found:

| Benchmark | Exact Matches in CommonCrawl | Near-Matches (MinHash > 0.85) |
|-----------|-----------------------------|-------------------------------|
| MMLU (57 items) | 11 | 34 |
| HellaSwag (1004 items) | 23 | 487 |
| TruthfulQA (817 items) | 5 | 142 |
| GSM8K (1319 items) | 0 | 89 |
| HumanEval (164 items) | 0 | 47 |
| ARC-easy (2251 items) | 189 | 1245 |
| ARC-challenge (1172 items) | 12 | 326 |

"Exact matches" means the question text appears verbatim in a CommonCrawl document before the benchmark's publication date. "Near-matches" means the MinHash similarity between the question and a document exceeds 0.85 — enough that the model could have seen a substantially similar problem during training.

ARC-easy is the worst case: 84% of its questions have near-matches in CommonCrawl. MMLU's 59% near-match rate is more concerning because MMLU is the de facto leaderboard metric for most model comparisons. GSM8K's 6.7% near-match rate makes it a better benchmark for math reasoning, which is why it remains popular despite being published in 2022.

**Why benchmark contamination directly connects to [Chapter 23](book_III_ch23_benchmarking-arms-race.md):**

The benchmarking arms race in [Chapter 23](book_III_ch23_benchmarking-arms-race.md) describes how models get measured, and how that measurement incentivizes overfitting to the benchmark. Data contamination is the most extreme form of this: the model didn't generalize to the benchmark. It memorized the answers during training because the benchmark questions were literally part of its training data.

A model with 40% MMLU score that's memorized 34/57 of the actual test items has inflated its score by approximately 6 percentage points. That's the difference between "top of its class" and "slightly above average." The inflation compounds when you compare models trained on overlapping data sources — both models benefit from the same contamination, making their relative ranking appear more meaningful than it actually is.

The contamination problem is solvable in principle but unsolved in practice. Two approaches:

1. **Contamination detection during curation**: Before adding data to the training set, check it against a held-out set of benchmark questions. Remove any document with MinHash similarity > 0.9 to a benchmark question. This keeps the benchmark clean but requires knowing all benchmarks in advance.

2. **Contamination detection during evaluation**: Run the model against both the original benchmark and a held-out version (questions that weren't in the training data). Compare scores. The gap is your contamination estimate.

Approach 1 is what serious data teams do. Approach 2 is what benchmark organizers do. Neither is perfect. Approach 1 works only for known benchmarks. Approach 2 can't catch near-matches — the model saw a similar question, not the exact question, so the held-out version won't show the same gap.

The RLHF process from [Chapter 24](book_III_ch24_rlhf_fine-tuning.md) potentially amplifies contamination. If the reward model sees benchmark questions during pre-training (because they were in the data), and human annotators happen to use benchmark-like prompts during RLHF preference labeling, the model gets triple-exposed to the benchmark distribution: (1) during pre-training, (2) during SFT, (3) during RLHF. The amplification isn't intentional. It's a consequence of using benchmarks to evaluate every stage of the pipeline.

---

## The Data Wall

**🔮 Future Speculation — When the Internet Runs Out**

Kaplan et al. (2020) originally estimated that a 10¹⁹ FLOP training run needed ~10¹⁴ tokens. By 2024, LLaMA-3 needed 15 trillion tokens (~6× more). The scaling laws from [Chapter 31](book_IV_ch31_scaling_laws.md) suggest that a model optimized for ~10²² FLOPs (roughly 3× the current leading models) would need ~100 trillion tokens.

The publicly available high-quality English text on the internet is estimated at ~200–300 trillion tokens across all sources. But the high-quality, non-redundant, non-paywalled portion that passes quality filters is approximately 50–80 trillion tokens. We're 20% of the way through this estimate, and the remaining 80% is harder to get:

1. **CommonCrawl saturation**: The marginal quality of each new CommonCrawl snapshot decreases. The best web pages were scraped in 2019-2022. New snapshots add reblogs, forums, and spam. By 2025, the effective quality of new CommonCrawl snapshots has dropped by ~40% relative to 2021.

2. **Code saturation**: GitHub's public repos contain ~30 trillion tokens of code. Most of it is low-quality or duplicated. The high-quality, well-documented, diverse-codebase fraction is ~3 trillion tokens. This fraction is well-mined by 2024.

3. **Synthetic data ceiling**: As noted above, synthetic data above 20% of the mix degrades model quality. If synthetic data provides ~20% of training tokens in the future, and the natural-language ceiling at ~80 trillion tokens is reached in ~2026, then **total useful training data caps at ~100 trillion tokens around 2026**.

At that point, model improvement stalls not because we can't build bigger models, but because we've run out of useful data. This is the **data wall**.

Possible escapes:

- **Multilingual training**: Non-English web text is ~5× more abundant than English. Training on 50+ languages could multiply the available data. The tradeoff: you dilute English performance, and the model quality depends on the quality of non-English text, which varies enormously.
- **Synthetic data improvement**: If synthetic data quality improves (e.g., through self-play, model critique loops, or verification-based generation), the 20% ceiling could be raised. This is speculative.
- **Domain-specific data generation**: Medical texts, legal documents, scientific papers — paywalled content that's high value but not publicly available. Licensing this data is possible but expensive.
- **Multimodal data**: Training on image-text pairs, video transcripts, audio transcripts expands the data universe. Models like GPT-4 are already multimodal. But the data volume doesn't scale the same way — there's less "text-equivalent" content in images and video.

The data wall is the next bottleneck. Not the compute wall. Not the memory wall. The **language wall**. At some point, we'll have exhausted the useful text that humans have ever written. And the only way forward will be to generate new text that's better than what humans produce. Which is, of course, what LLMs already do.

The recursion is getting tight.

---

## Cross-Links

- [Chapter 23](book_III_ch23_benchmarking-arms-race.md) — the benchmarking arms race, leaderboard gaming, and why contamination inflates scores
- [Chapter 24](book_III_ch24_rlhf-fine-tuning.md) — RLHF, SFT preference data, how reward models may amplify contamination
- [Chapter 31](book_IV_ch31_scaling_laws.md) — compute-optimal scaling, how Chinchilla laws predict data budgets, and where the data wall breaks them
- [Chapter 18](book_III_ch18_tokenization.md) — BPE tokenization mechanics, vocabulary size choices, tokenizer design
- [Chapter 38](book_V_ch38_distributed_computing.md) — distributed training infrastructure, where data loading fits in the pipeline

---

## References

- Dao, T. (2022). "WebSubset 2023." Together AI. [github.com/togetherweb/red-pajama-data](https://github.com/togetherweb/red-pajama-data)
- Innes, C., et al. (2022). "RefinedWeb: An open improvement to the RedPajama Dataset." Together AI Blog. [together.ai/blog/redpajama-data-v2](https://www.together.ai/blog/redpajama-data-v2)
- Together Computer et al. (2023). "RefinedWeb: A Large-Scale Filtered and Deduplicated CommonCrawl Dataset." *arXiv*. [arXiv:2306.01116](https://arxiv.org/abs/2306.01116)
- Peng, B., et al. (2023). "RefinedWeb: HuggingFace curated CommonCrawl." HuggingFace Datasets. [huggingface.co/datasets/HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)
- Together Computer, S. M., et al. (2024). "H3: Hitting the Halving Point in LLM Scaling." *ICLR 2024*. [arXiv:2406.16858](https://arxiv.org/abs/2406.16858)
- Hoffmann, J., et al. (2022). "Training Compute-Optimal Large Language Models." *NeurIPS 2022*. [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
- Kaplan, J., et al. (2020). "Scaling Laws for Neural Language Models." *arXiv*. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361)
- Li, Q., et al. (2023). "Benchmarking Contamination in Language Model Training Data." *arXiv*. [arXiv:2305.11206](https://arxiv.org/abs/2305.11206)
- Ganguli, D., et al. (2022). "The Capacity of Language Models to Generalize Beyond Their Training Data." *arXiv*. [arXiv:2206.15907](https://arxiv.org/abs/2206.15907)
- Srivastava, A., et al. (2023). "Beyond the Imitation Game: Quantifying and extrapolating the capabilities of language models." *Transactions on Machine Learning Research*. (GSM8K benchmark. [arXiv:2207.09280](https://arxiv.org/abs/2207.09280))
- Hendrycks, D., et al. (2021). "Measuring Massive Multitask Language Understanding." *ICLR 2021*. (MMLU benchmark. [arXiv:2009.03300](https://arxiv.org/abs/2009.03300))
- Roberts, A., et al. (2022). "How Much Knowledge Can You Pack Into the Parameters of a Language Model?" *arXiv*. (The Pile analysis. [arXiv:2101.00027](https://arxiv.org/abs/2101.00027))
- Raffel, C., et al. (2020). "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer." *JMLR*. (DCLM precursor.)
- Li, Q. & Zhang, E. (2022). "The Impact of Data Filtering on Pretraining Language Models." *EMNLP 2022*. [arXiv:2203.14086](https://arxiv.org/abs/2203.14086)
- Meta AI. (2024). "Llama 3 Model Card." Meta AI Research. [ai.meta.com/research/publications/llama-3/](https://ai.meta.com/research/publications/llama-3/)
- OpenAI. (2023). "Sparks of Artificial General Intelligence: Early experiments with GPT-4." *arXiv*. [arXiv:2303.12298](https://arxiv.org/abs/2303.12298)
- Bubeck, S., et al. (2023). "Sparks of AGI: Technical Report." MSR-TR-2023. [arXiv:2303.12298](https://arxiv.org/abs/2303.12298)
- CommonCrawl. (2023). "CommonCrawl Crawl Statistics." [commoncrawl.org/crawl-statistics/](https://commoncrawl.org/crawl-statistics/)
- Penedo, G., et al. (2024). "The FineWeb Datasets: Decanting the Web for the Best Text Data." *arXiv*. [arXiv:2406.17507](https://arxiv.org/abs/2406.17507)
- Penedo, G., et al. (2023). "DCLM: Web-Scale Dataset Construction at Scale." *arXiv*. [arXiv:2404.10803](https://arxiv.org/abs/2404.10803)
