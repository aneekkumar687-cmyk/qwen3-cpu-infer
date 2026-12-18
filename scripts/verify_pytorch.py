#!/usr/bin/env python3
"""Compare qwen3-cpu-infer binary FP32 logits against PyTorch / HuggingFace reference.

Metrics reported:
  - KL(P_ref || P_engine)
  - Max & mean absolute logit error
  - Cosine similarity
  - Top-1 token agreement

Usage:
  ./build/cpuinfer --model models/qwen3.gguf --prompt "The capital of France is" \
      --max-tokens 1 --dump-logits logits_cpp.bin
  python3 scripts/verify_pytorch.py --model Qwen/Qwen3-0.6B \
      --prompt "The capital of France is" --logits logits_cpp.bin
"""
import argparse
import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p_c = np.clip(p, eps, 1.0)
    q_c = np.clip(q, eps, 1.0)
    return float(np.sum(p_c * (np.log(p_c) - np.log(q_c))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--logits", required=True, help="Binary FP32 logits dumped by cpuinfer")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cpp_logits = np.fromfile(args.logits, dtype=np.float32)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()

    inputs = tok(args.prompt, return_tensors="pt")
    with torch.no_grad():
        ref_logits = model(**inputs).logits[0, -1].cpu().numpy().astype(np.float32)

    n = min(len(cpp_logits), len(ref_logits))
    c, r = cpp_logits[:n], ref_logits[:n]

    p_ref = softmax(r)
    p_cpp = softmax(c)
    diff = np.abs(r - c)
    cos = float(np.dot(r, c) / (np.linalg.norm(r) * np.linalg.norm(c) + 1e-12))

    print(f"Compared vocab slice:  {n}")
    print(f"KL(ref || cpp):        {kl_divergence(p_ref, p_cpp):.6e}")
    print(f"Max |logit diff|:      {diff.max():.6e}")
    print(f"Mean |logit diff|:     {diff.mean():.6e}")
    print(f"Cosine similarity:     {cos:.8f}")
    print(f"Top-1 ref / cpp:       {int(r.argmax())} / {int(c.argmax())} "
          f"({'MATCH' if r.argmax() == c.argmax() else 'MISMATCH'})")


if __name__ == "__main__":
    main()
