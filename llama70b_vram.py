"""Llama 70B (Llama 3.x architecture) GPU memory budget: weights + KV cache + runtime overhead.

Usage: python llama70b_vram.py [context_tokens]
All sizes in decimal GB. Assumptions are constants at the top; change them for your setup.
"""
import sys

PARAMS_B = 70.55            # Llama 3.3 70B parameter count, billions
LAYERS, KV_HEADS, HEAD_DIM = 80, 8, 128
WEIGHTS_GB = {"BF16": PARAMS_B * 2, "FP8": PARAMS_B * 1, "INT4 (AWQ/GPTQ)": 40.5}
KV_BYTES = {"BF16": 2, "FP8": 1}
OVERHEAD_GB_PER_GPU = 4.0   # CUDA context, activations, CUDA graphs (assumption, measure yours)
MEM_UTIL = 0.90             # vLLM default gpu_memory_utilization

# name: (GPUs, VRAM per GPU in GB, lowest in-stock on-demand EverXCloud price, USD per GPU-hour, read 2027-01-01 03:33 UTC)
# Marketplace row: RTX PRO 6000. Premium rows: H100 SXM, H200, B200, B300 (no Marketplace stock for them on 2027-01-01); the price is the one of the same server size as the row (1x, 2x).
SETUPS = {
    "1x RTX PRO 6000 Blackwell 96 GB": (1, 96, 1.29),   # Marketplace, Server Edition (Premium: 1.77)
    "1x H100 SXM 80 GB": (1, 80, 4.80),   # Premium, 1x server
    "2x H100 SXM 80 GB (TP=2)": (2, 80, 4.61),   # Premium, 2x server
    "1x H200 141 GB": (1, 141, 7.80),  # Premium, 1x server
    "1x B200 180 GB": (1, 180, 11.63),  # Premium, 1x server
    "1x B300 288 GB": (1, 288, 13.66),  # Premium 1x server (B300 Marketplace is 7.50 per GPU but only as a whole 8-GPU server; Premium 8-GPU server: 9.00 per GPU)
}


def kv_gb_per_token(kv_dtype: str) -> float:
    return 2 * LAYERS * KV_HEADS * HEAD_DIM * KV_BYTES[kv_dtype] / 1e9


def main(context: int) -> None:
    print(f"KV cache per token: BF16 {kv_gb_per_token('BF16')*1e3:.3f} MB, FP8 {kv_gb_per_token('FP8')*1e3:.3f} MB")
    print(f"KV cache for one {context:,}-token sequence (BF16): {kv_gb_per_token('BF16')*context:.1f} GB\n")
    print("| Setup | Weights | Fits | KV room (GB) | Tokens in cache (BF16 KV) | Full sequences | $/hour | $ per sequence-slot-hour |")
    print("|---|---|---|---|---|---|---|---|")
    for name, (n, vram, price) in SETUPS.items():
        usable = n * vram * MEM_UTIL - n * OVERHEAD_GB_PER_GPU
        for w, wgb in WEIGHTS_GB.items():
            room = usable - wgb
            if room <= 0:
                print(f"| {name} | {w} | no | - | - | - | {n*price:.2f} | - |")
                continue
            tokens = room / kv_gb_per_token("BF16")
            seqs = int(tokens // context)
            per = f"{n*price/seqs:.3f}" if seqs else "-"
            print(f"| {name} | {w} | yes | {room:.1f} | {tokens:,.0f} | {seqs} | {n*price:.2f} | {per} |")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8192)
