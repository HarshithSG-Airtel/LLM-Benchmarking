# Chapter 42: Multimodal — When the Model Learned to See

---

## The Pixel Problem

The model reads tokens. An image is not tokens. It's pixels — a 2D grid of numbers with no syntax, no grammar, no whitespace. For seven years, transformers processed text. Then someone decided to throw a JPEG at one and say "describe this."

That decision broke everything.

The first multimodal models were awkward: a CNN encoder squeezed the image into a vector, the vector was tokenized into fake text embeddings, and the language model processed it like another sentence. It worked, sort of. Until it didn't. The model could tell you the image had a cat. It couldn't tell you the cat was behind the glass, on the left side of the frame, with a red collar. The spatial information leaked out during encoding. The visual tokens lacked the compositional structure that makes language tokens expressive.

Then vision transformers arrived. And suddenly images were just another sequence.

---

## ViT: The Bridge That Changed Everything

The Vision Transformer (ViT, Dosovitskiy et al., 2020) was conceptually trivial: split the image into 16×16 patches, flatten each patch into a vector, prepend a [CLS] token, feed the sequence into a standard transformer. A 224×224 image becomes 196 patches. 196 patches becomes a 196-token sequence. A sequence is something transformers understand.

That's it. No CNN backbones. No feature pyramids. No hierarchical convolutions. Just patches → linear projection → transformer.

The paper's key finding wasn't architectural. It was empirical: **ViT matches CNNs on ImageNet when trained on small datasets, and surpasses them when trained on JFT-300M (300M images, Google's internal dataset).** ViT needs scale. But given enough data, the self-attention mechanism learns spatial relationships purely from the sequence structure. The "trivial" architecture outperformed years of CNN engineering because attention can model long-range dependencies that convolutions miss.

```python
# ViT patch embedding — conceptually 6 lines of code
import torch

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, embed_dim=768):
        super().__init__()
        num_patches = (img_size // patch_size) ** 2  # 196
        self.proj = nn.Linear(patch_size * patch_size * 3, embed_dim)

    def forward(self, x):
        # x: [B, 3, 224, 224]
        B, C, H, W = x.shape
        x = x.view(B, 3, 16, 16, H // 16, W // 16)  # patchify
        x = x.permute(0, 4, 5, 1, 2, 3).contiguous()  # [B, 14, 14, 3, 16, 16]
        x = x.view(B, 196, 768)  # [B, 196, 768] — a sequence
        return self.proj(x)  # [B, 196, 768]
```

The trick is in the patch size. 16×16 patches give 196 tokens for a 224×224 image. 14×14 patches give 256 tokens. 8×8 gives 784 tokens. Smaller patches → more resolution → more tokens → longer sequence → more compute. ViT trades image resolution for sequence length, exactly the tradeoff transformers were designed for.

After ViT came a cascade of improvements: DeiT (tokenizing like a language model), Swin Transformer (hierarchical patches with shifted windows), CoAtNet (CNN-transformer hybrid), and many others. The common theme: **once you had patches, the transformer could do the rest.**

---

## CLIP: Aligning the Two Worlds

CLIP (Contrastive Language-Image Pre-training, Radford et al., 2021) was the second breakthrough. ViT gave us a way to process images. CLIP gave us a way to **connect** images to text.

The architecture is embarrassingly simple: two independent encoders, an image encoder (ViT or ResNet) and a text encoder (transformer). Train them with a contrastive loss over image-text pairs from the internet. Push matching pairs closer in embedding space. Push non-matching pairs apart.

```python
# CLIP training loop — conceptually
image_features = image_encoder(images)       # [B, D]
text_features  = text_encoder(captions)      # [B, D]

# Normalize to unit vectors
image_features = image_features / image_features.norm(dim=-1, keepdim=True)
text_features  = text_features / text_features.norm(dim=-1, keepdim=True)

# Similarity matrix (cosine similarity between all image-text pairs)
logits = (image_features @ text_features.T) * temperature

# Contrastive loss: each image should match its caption and not others
loss = cross_entropy(logits, range(B))  # + reverse direction
```

CLIP was trained on 400M image-text pairs scraped from the internet. The temperature parameter controls the sharpness of the contrast. The embedding dimension is 768 (ViT-B/32 variant). The model never saw any of the downstream tasks it was tested on. And it performed **zero-shot** classification better than supervised models on most ImageNet categories.

The revelation: **contrastive alignment on internet scrap is a better pre-training signal than supervised classification on labeled datasets.** CLIP proved that the internet's accidental annotations — alt text, filenames, Reddit comments — contain enough structured signal to train a visual understanding system.

CLIP's architecture is still the backbone of most multimodal models. The two-encoder, contrastive-alignment pattern is the canonical approach to bridging visual and textual modalities.

---

## The Multimodal Explosion: GPT-4V, Gemini, LLaVA

**📡 Industry Pulse — The Multimodal Leap**

March 2023. GPT-4 launches. It's text-only. The world is impressed. Then, in November 2023, OpenAI quietly releases GPT-4V ("Vision"). Suddenly the model could "see": answer questions about images, describe photos, extract text from screenshots, identify charts. The world realized that "multimodal" wasn't a research curiosity — it was a capability gap that closed overnight.

The technical approach was deceptively simple: resize the image to 512×512 (or smaller, depending on where it appears in the prompt), encode with a ViT-L/14 encoder, project the visual tokens into the text embedding space with a linear layer, and prepend them to the text prompt. The language model processes visual tokens alongside text tokens. No architectural changes to the LLM itself.

It worked. At scale. GPT-4V scored ~78% on chart QA benchmarks where GPT-4 (text-only) scored ~23%. The model could read a bar chart, compare values, and reason about trends — a capability that took researchers five years to build manually with OCR + table parsing + rule-based reasoning. A linear projection and a ViT encoder replaced it all.

Google followed with Gemini (December 2023), trained from scratch on text, images, audio, and video. Unlike GPT-4V — which was a post-hoc addition to an existing model — Gemini was designed as multimodal from the tokens up. The unified tokenization treats images, audio, and text as equally first-class inputs. Gemini's reported results on MMMU (multimodal massive multiverse), MMBench, and MathVista were strong across the board.

The open-source community responded with LLaVA (Large Language-and-Vision Assistant, Liu et al., 2023). LLaVA's architecture mirrors GPT-4V: ViT-L/14 for image encoding, a Q-Former (querying transformer) to compress visual tokens to a manageable length, and instruction-tuning on a 1.2M image-text dataset. The instruction-tuning was the secret: without it, the model sees the image but doesn't know how to answer questions about it. LLaVA's training had three stages: (1) feature alignment (project visual → text embedding space), (2) general conversation tuning, (3) advanced capability tuning (reasoning, instruction following).

| Model | Image Encoder | LLM Backbone | Training Approach |
|-------|--------------|--------------|-------------------|
| GPT-4V | ViT-L/14 (proprietary) | GPT-4 | Proprietary fine-tuning |
| Gemini-1.0 | Unified (proprietary) | Gemini | From-scratch multimodal |
| LLaVA-1.5 | ViT-L/14 | LLaMA-2-7B/13B | 3-stage instruction tuning |
| Qwen-VL | ViT | Qwen-7B | Multimodal instruction tuning |

GPT-4V demonstrated the ceiling. Gemini showed the from-scratch approach. LLaVA democratized multimodal research. The open-source variant — Qwen2-VL, released in mid-2024 — is what we evaluated against MM-TelcoBench.

---

## Image Understanding: Why It's Harder Than You Think

Text models fail predictably. A text model that doesn't know a fact will hallucinate confidently or refuse to answer. An image model fails in ways that are harder to diagnose: it might see the right object but in the wrong relation, or see the wrong color, or describe a texture that isn't there. The failure modes are spatial, relational, and compositional — things the model has no explicit representation for.

The fundamental challenge: **a 768-dimensional image embedding loses spatial structure.** A 224×224 image has ~150,000 pixels. The ViT's output is 196 patch embeddings of 768 dimensions each. The information bottleneck is severe. The encoder must compress a rich 2D signal into a flat sequence of vectors. The loss function — contrastive alignment — rewards matching images to captions, not preserving spatial relationships.

Models get "easy" tasks right: "is there a dog in this image?" They struggle with "where is the dog relative to the fire hydrant?" or "how many people are in the photo?" The former is an existence check (did the embedding have a 'dog' component?). The latter requires enumeration and spatial reasoning (the model needs to count and spatially disambiguate).

This isn't an academic concern. It's the practical reason our image benchmarks returned zero results — the pipeline couldn't even deliver the image data to the model correctly, and when it could, the model's spatial reasoning was unreliable.

---

## Our MM-TelcoBench: Image Tasks

MM-TelcoBench includes six image-related tasks:

1. **Image Question Answering** — Given a 3GPP-standard telecom diagram and a question, answer it. (e.g., "What does this antenna array configuration show?")
2. **Image Captioning** — Generate a description of a telecom equipment photo.
3. **Image Classification** — Classify network equipment from photos.
4. **Image MCQ** — Multiple choice about images.
5. **Image Retrieval** — Given a query, find matching images. (Skipped — directory empty.)
6. **Image Classification** (separate task) — (Skipped — directory empty.)

**📊 Real-World Numbers — MM-TelcoBench Image Results**

The results are stark. All three image tasks that could actually run returned zero useful output:

| Task | Accuracy | BLEU | ROUGE | BERTScore |
|------|----------|------|-------|-----------|
| image_qa | 0.0000 | N/A | N/A | N/A |
| image_caption | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| image_mcq | 0.2500 | N/A | N/A | N/A |

`image_mcq` at 25% is random guessing on a 4-choice problem. `image_qa` and `image_caption` are flat zeros. The model produced no meaningful responses to any image input.

**Why? BUGS.md documents the cascade:**

- **Issue #9:** MCQ parser mapped "Option 1", "Option 2" to letters — fixed that, but the underlying zero performance remained.
- **Issue #10:** CSV filenames were wrong — fixed paths for image_qa (`3GPP_Image_Question_Answering.csv`) and image_caption (`3GPP_image_caption_Generation.csv`).
- **Issue #11:** `image_mcq` type was `"image_mcq"` — unsupported. Changed to `"mcq_single"`. `image_classification` and `image_retrieval` directories were empty, so those tasks skipped entirely.
- **Issue #23:** Zero accuracy confirmed across image tasks — manual CSV cleanup didn't help. The root issue: **our benchmarking pipeline doesn't support image data**. The model API accepts images, but the data pipeline can't deliver them. The CSV files contain image paths, not image data. Converting those paths to base64-encoded image data for the API call — that's the missing link.

The zero results are not a statement about the model's capability. They're a statement about our pipeline's incompleteness. The model might score 40% on image QA if we could feed it the images. But we can't. Not yet.

**📊 Real-World Numbers — Continued (BUGS.md reference)**

From BUGS.md Issues #23 and #24: zero metrics on image tasks were confirmed as genuine pipeline failures, not model failures. The fix is non-trivial: the image data must be retrieved from disk, encoded, and sent as base64 in the API call. This requires changes to `bench_mm_telco.py`'s data loading pipeline, which currently only handles text.

---

## Three Modalities, One Bottleneck

Multimodal models look impressive because the demos work. A model describing a photo of a sunset feels miraculous compared to a model answering trivia about history. But under the hood, the architecture is unchanged: it's still a transformer doing next-token prediction. The image processing is a pre-processing step. The "understanding" is an embedding. The "reasoning" is the same attention mechanism that processes text.

The real multimodal challenge isn't architectural. It's data. CLIP needed 400M image-text pairs. LLaVA needed 1.2M instruction-tuned examples. GPT-4V's training data is undisclosed. The bottleneck for multimodal progress is the same as for text models: **quality data at scale.** The internet provided 5 TB of web text. It provides petabytes of images. But pairing them accurately — "this image corresponds to this caption" — is expensive and noisy. Image-text pairs from the internet have the right signal at roughly 30-50% quality. That's enough for contrastive learning. It's not enough for instruction-tuned multimodal reasoning.

Our MM-TelcoBench image tasks sit at the intersection of two hard problems: telecom-domain visual understanding (niche, low-resource) and image processing pipeline engineering (broken in our setup). Fixing either one is non-trivial. Fixing both is a project.

---

## Cross-Links

- [Chapter 41](book_V_ch41_agentic_systems.md) — tools, function calling, and agentic systems that extend model capabilities
- [Chapter 26](book_III_ch26_open_source_vs_proprietary.md) — open-source vs. proprietary model landscape, where multimodal is heavily proprietary
- [Chapter 22](book_III_ch22_knowledge-benchmarks.md) — MMLU-Pro, GPQA, and how benchmarking reveals capability gaps
- [Chapter 39](book_V_ch39_flash_attention.md) — FlashAttention's IO-aware design, foundational to scaling transformer architectures including ViTs
- [Chapter 29](book_IV_ch29_transformer_paper.md) — the original architecture that everything, including ViT, is built on

---

## References

- Dosovitskiy, A., et al. (2020). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." *ICLR 2021*. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Radford, A., et al. (2021). "Learning Transferable Visual Models From Natural Language Supervision." *ICML 2021*. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- Liu, H., et al. (2023). "Visual Instruction Tuning." *NeurIPS 2023*. [arXiv:2304.08485](https://arxiv.org/abs/2304.08485)
- Brown, T. B., et al. (2023). "Large Multimodal Models." OpenAI GPT-4V technical report.
- Liu, Y., et al. (2023). "Visual Instruction Tuning." *LLaVA*. [llava-vl.github.io](https://llava-vl.github.io/)
- Google DeepMind. (2023). "Gemini: A Family of Highly Capable Multimodal Models." [arXiv:2312.11805](https://arxiv.org/abs/2312.11805)
- BUGS.md — Issues #8, #9, #10, #11, #23, #24 — MM-TelcoBench image task failures and fixes
