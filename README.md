# How much GPU memory does Llama 70B need for inference?

**Short answer:** Llama 70B needs about 141 GB for its weights in BF16, 71 GB in FP8 and about 40 GB in 4-bit, plus 0.33 MB of KV cache for every token held in context. In practice that means BF16 does not fit on one 141 GB H200, FP8 does not fit on one 80 GB H100, and the GPU you pick decides how many 8K-token conversations you can serve at once, not just whether the model loads.

This repository is a small, dependency-free budget for serving a Llama 3.x 70B model (Llama 3.1 70B, Llama 3.3 70B and fine-tunes with the same architecture). It gives the arithmetic, a table for six common single-node setups, and a script you can change for your own numbers.

```
python llama70b_vram.py          # 8,192-token sequences
python llama70b_vram.py 32768    # 32K-token sequences
```

## The three numbers that matter

**1. Weights.** Llama 3.3 70B has about 70.55 billion parameters.

| Precision | Bytes per parameter | Weight memory |
|---|---|---|
| BF16 / FP16 | 2 | 141.1 GB |
| FP8 | 1 | 70.6 GB |
| INT4 (AWQ / GPTQ, group size 128) | ~0.57 effective | ~40.5 GB |

The 4-bit figure is higher than "70 / 2 = 35" because the embedding and output layers usually stay in 16-bit (about 2.1 billion parameters, 4.2 GB) and each group of 128 weights carries its own scale and zero point.

**2. KV cache.** Llama 3 uses grouped-query attention: 80 layers, 8 key/value heads, head dimension 128. Per token:

```
2 (K and V) x 80 layers x 8 heads x 128 dims x 2 bytes = 327,680 bytes = 0.328 MB   (BF16 KV)
                                                         = 0.164 MB   (FP8 KV)
```

One 8,192-token conversation therefore holds 2.7 GB of KV cache, one 32,768-token conversation 10.7 GB, and a single full 128K context 43 GB. This is the number most "how much VRAM" answers leave out, and it is the one that sets your concurrency.

**3. Runtime overhead.** vLLM reserves 90% of each GPU by default (`gpu_memory_utilization=0.9`), and the CUDA context, activations and CUDA graphs take a few more GB per GPU. The script assumes 4 GB per GPU. Measure yours: start the server and read the "KV cache size" line vLLM prints at startup.

## What fits, and what an 8K slot costs

Usable memory = GPUs x VRAM x 0.9 − 4 GB per GPU. KV room = usable − weights. "Full sequences" is how many 8,192-token conversations fit in the KV cache at the same time. Prices are the lowest in-stock on-demand price per GPU-hour at EverXCloud, read from everxcloud.ai/pricing.json on January 1, 2027 at 03:33 UTC, tax excluded: Marketplace for the RTX PRO 6000 Server Edition ($1.29; Premium $1.77), Premium for the H100 SXM, H200, B200 and B300 ($13.66 for a 1-GPU server, $9.00 per GPU in an 8-GPU server; the B300 is also on the Marketplace at $7.50 per GPU, but only as a whole 8-GPU server), each priced for the server size in its row (1x or 2x; 8-GPU servers cost less per GPU).

| Setup | Weights | Fits | KV room (GB) | Tokens in cache (BF16 KV) | Full sequences | $/hour | $ per sequence-slot-hour |
|---|---|---|---|---|---|---|---|
| 1x RTX PRO 6000 Blackwell 96 GB | BF16 | no | - | - | - | 1.29 | - |
| 1x RTX PRO 6000 Blackwell 96 GB | FP8 | yes | 11.9 | 36,163 | 4 | 1.29 | 0.323 |
| 1x RTX PRO 6000 Blackwell 96 GB | INT4 (AWQ/GPTQ) | yes | 41.9 | 127,869 | 15 | 1.29 | 0.086 |
| 1x H100 SXM 80 GB | BF16 | no | - | - | - | 4.80 | - |
| 1x H100 SXM 80 GB | FP8 | no | - | - | - | 4.80 | - |
| 1x H100 SXM 80 GB | INT4 (AWQ/GPTQ) | yes | 27.5 | 83,923 | 10 | 4.80 | 0.480 |
| 2x H100 SXM 80 GB (TP=2) | BF16 | no | - | - | - | 9.22 | - |
| 2x H100 SXM 80 GB (TP=2) | FP8 | yes | 65.5 | 199,738 | 24 | 9.22 | 0.384 |
| 2x H100 SXM 80 GB (TP=2) | INT4 (AWQ/GPTQ) | yes | 95.5 | 291,443 | 35 | 9.22 | 0.263 |
| 1x H200 141 GB | BF16 | no | - | - | - | 7.80 | - |
| 1x H200 141 GB | FP8 | yes | 52.4 | 159,760 | 19 | 7.80 | 0.411 |
| 1x H200 141 GB | INT4 (AWQ/GPTQ) | yes | 82.4 | 251,465 | 30 | 7.80 | 0.260 |
| 1x B200 180 GB | BF16 | yes | 16.9 | 51,575 | 6 | 11.63 | 1.938 |
| 1x B200 180 GB | FP8 | yes | 87.5 | 266,876 | 32 | 11.63 | 0.363 |
| 1x B200 180 GB | INT4 (AWQ/GPTQ) | yes | 117.5 | 358,582 | 43 | 11.63 | 0.270 |
| 1x B300 288 GB | BF16 | yes | 114.1 | 348,206 | 42 | 13.66 | 0.325 |
| 1x B300 288 GB | FP8 | yes | 184.6 | 563,507 | 68 | 13.66 | 0.201 |
| 1x B300 288 GB | INT4 (AWQ/GPTQ) | yes | 214.7 | 655,212 | 79 | 13.66 | 0.173 |

The B300 row uses the card's full 288 GB; usable memory is computed with the same 0.9 factor and 4 GB reserve as every other row.

## What the table says

- **BF16 on one H200 is a trap.** 141 GB of weights on a 141 GB card leaves nothing for the KV cache. The smallest single GPU that serves BF16 Llama 70B is a B200, and even there only six 8K conversations fit.
- **FP8 is the default worth starting from.** Quality on FP8 checkpoints of Llama 3.x 70B is close to BF16 for most chat and RAG workloads, and it halves the weight memory. One H200 then holds 19 concurrent 8K conversations; one B300 holds 68.
- **4-bit on a 96 GB card is the low-cost floor.** An RTX PRO 6000 Blackwell with an AWQ checkpoint keeps 15 conversations of 8K tokens in memory for $1.29 an hour. It will be slower per token than an H100 or H200, so check latency before you commit, but for internal tools and batch jobs it is hard to beat.
- **Two H100s are rarely better than one H200 or B300.** Tensor parallelism over two cards costs $9.22 an hour here and still cannot hold BF16 weights.
- **A GH200 96 GB fits the same rows.** It has the same 96 GB as the RTX PRO 6000, so the FP8 (4 sequences) and 4-bit (15 sequences) rows apply unchanged, but its HBM3 reads about 4 TB/s against 1.8 TB/s, which is what sets tokens per second when decoding. On the EverXCloud Marketplace it was $2.52 an hour on 31 Dec 2026, so $0.63 per FP8 slot-hour and $0.168 per 4-bit slot-hour: [GH200 96 GB card page](https://everxcloud.ai/en/gpu/gh200-96gb?utm_source=github&utm_medium=parasite&utm_campaign=ps-vram-llama-70b).
- **Long context changes the answer.** At 32K tokens per conversation, divide the "Full sequences" column by four. A single 128K-token request needs 43 GB of KV cache on its own, which rules out every 4-bit setup on an 80 GB card.

"Sequence-slot-hour" is a memory number, not a throughput number. It tells you the price of keeping one conversation resident; tokens per second depend on the GPU's compute and bandwidth, batch size and your prompt lengths.

## Serving it with vLLM

```bash
# FP8 on one H200 or B300, 8K context per request, FP8 KV cache doubles the slots
vllm serve meta-llama/Llama-3.3-70B-Instruct \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
```

With `--kv-cache-dtype fp8` the KV cache per token drops to 0.164 MB, so every "Tokens in cache" value in the table doubles. Test output quality on your own prompts before relying on it.

## Before you rent

1. Pick the precision first (BF16, FP8, 4-bit), from a quality test on your prompts.
2. Decide the longest context you must support and how many users are active at once.
3. Multiply: users x context tokens x 0.328 MB. Add the weights and 4 GB per GPU. Divide by 0.9.
4. Rent the lowest-priced GPU whose memory exceeds that number, run vLLM once, and read the KV cache size it reports.

Card pages with today's price for the setups above: [RTX PRO 6000 96 GB](https://everxcloud.ai/en/gpu/rtx-pro-6000-96gb?utm_source=github&utm_medium=parasite&utm_campaign=ps-vram-llama-70b) (4-bit and FP8), [H200 141 GB](https://everxcloud.ai/en/gpu/h200-141gb?utm_source=github&utm_medium=parasite&utm_campaign=ps-vram-llama-70b) (FP8), [H100 SXM 80 GB](https://everxcloud.ai/en/gpu/h100-sxm-80gb?utm_source=github&utm_medium=parasite&utm_campaign=ps-vram-llama-70b) (4-bit, or two for FP8). The table's prices are the 30 Dec 2026 snapshot; the card pages show the current ones.

Live prices for every GPU in the table, and a VRAM calculator for other models, are in the EverXCloud guide: https://everxcloud.ai/en/guides/how-much-vram-for-an-llm?utm_source=github&utm_medium=parasite&utm_campaign=ps-vram-llama-70b

## Limitations

The parameter count and architecture are Llama 3.x 70B. Other 70B models (Qwen, DeepSeek distills) have different layer and head counts; change the constants at the top of the script. Overhead varies with the inference engine, CUDA graph settings and batch size. Prices change every few minutes.

Written by Zachary Astruc, EverXCloud. License: CC BY 4.0 for the text and table, MIT for the script.
