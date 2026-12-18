#!/usr/bin/env python3
"""First-principles Roofline model calculator for CPU autoregressive LLM decode.

Computes arithmetic intensity (FLOP/byte), memory-bandwidth ceiling, and
expected decode tokens/sec for a given model size and CPU memory bandwidth.

Example:
  python3 scripts/roofline.py --params-b 0.6 --bytes-per-param 2 --mem-bw-gbs 50 --peak-gflops 120
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--params-b", type=float, default=0.6, help="Model parameters in billions")
    p.add_argument("--bytes-per-param", type=float, default=2.0, help="2=BF16/F16, 4=F32, 0.5=Q4")
    p.add_argument("--mem-bw-gbs", type=float, default=50.0, help="Sustained DRAM bandwidth (GB/s)")
    p.add_argument("--peak-gflops", type=float, default=120.0, help="Single/multi-core peak GFLOP/s")
    p.add_argument("--batch", type=int, default=1, help="Batch size during decode")
    args = p.parse_args()

    weight_bytes = args.params_b * 1e9 * args.bytes_per_param
    # Approximate forward FLOPs for decode: 2 * P * batch
    flops = 2.0 * args.params_b * 1e9 * args.batch
    intensity = flops / weight_bytes  # FLOP/byte

    ridge_point = args.peak_gflops / args.mem_bw_gbs  # FLOP/byte
    mem_ceiling_tok_s = (args.mem_bw_gbs * 1e9) / weight_bytes * args.batch
    compute_ceiling_tok_s = (args.peak_gflops * 1e9) / (2.0 * args.params_b * 1e9)

    regime = "MEMORY-BOUND" if intensity < ridge_point else "COMPUTE-BOUND"
    print("=== Roofline Decode Analysis ===")
    print(f"Weight footprint:      {weight_bytes / 1e9:.2f} GB")
    print(f"FLOPs per decode step: {flops / 1e9:.2f} GFLOPs (batch={args.batch})")
    print(f"Arithmetic intensity:  {intensity:.2f} FLOP/byte")
    print(f"Hardware ridge point:  {ridge_point:.2f} FLOP/byte")
    print(f"Regime:                {regime}")
    print(f"Memory ceiling:        {mem_ceiling_tok_s:.2f} tok/s")
    print(f"Compute ceiling:       {compute_ceiling_tok_s:.2f} tok/s")
    print(f"Attainable ceiling:    {min(mem_ceiling_tok_s, compute_ceiling_tok_s):.2f} tok/s")


if __name__ == "__main__":
    main()
