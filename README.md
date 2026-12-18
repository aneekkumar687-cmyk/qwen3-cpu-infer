# qwen3-cpu-infer

A zero-dependency, from-scratch **C++20 LLM CPU inference engine** implementing the Qwen3 Transformer architecture end-to-end — from raw memory-mapped GGUF binary parsing and byte-level BPE tokenization to QK-Norm, RoPE, Grouped-Query Attention (GQA), SwiGLU, contiguous KV caching, per-operator profiling, and PyTorch KL-divergence verification.

No PyTorch, ONNX Runtime, llama.cpp, or external C++ libraries are used at runtime.

---

## Architecture

```mermaid
flowchart LR
    A["model.gguf<br/>(disk)"] -->|"mmap / CreateFileMapping<br/>(zero-copy RAII)"| B["GGUFFile Parser<br/>(v2/v3 metadata & views)"]
    B --> C["BPETokenizer<br/>(UTF-8 byte-to-Ġ + merges)"]
    B --> D["Qwen3Model<br/>(non-owning TensorViews)"]
    C -->|"token IDs"| E["InferenceEngine<br/>(prefill + decode loop)"]
    D --> E
    E <--> F["KVCache<br/>([layer][pos][kv_head][dim])"]
    E --> G["ComputeBackend<br/>(RMSNorm, QK-Norm, RoPE,<br/>GQA, SwiGLU, MatMul)"]
    E --> H["Sampler + Profiler<br/>(greedy / top-p, ns timing)"]
```

### Module Layout

| File | Responsibility |
| --- | --- |
| `include/infer/mapped_bytes.hpp` | Cross-platform RAII read-only memory-mapped file wrapper (`mmap` on POSIX, `CreateFileMappingA` on Windows) with custom `std::unique_ptr` deleter. |
| `include/infer/gguf.hpp`, `src/gguf.cpp` | Bounds-checked GGUF v2/v3 binary parser reading little-endian headers, typed metadata KV pairs, alignment padding, and zero-copy `std::span<const std::byte>` tensor slices. |
| `include/infer/tokenizer.hpp`, `src/tokenizer.cpp` | Byte-level BPE tokenizer matching GPT-2/Qwen3 GGUF vocabularies: Unicode byte bijection (e.g., `0x20` → `Ġ`), longest-first special token matching, rank-ordered pair merging, and ChatML formatting. |
| `include/infer/model.hpp`, `src/model.cpp` | Qwen3 hyperparameter extraction, tied-embedding handling, and zero-copy `TensorView` mapping across all Transformer blocks. |
| `include/infer/kv_cache.hpp` | Contiguous `[layer][pos][kv_head][head_dim]` KV cache layout with analytic byte-footprint estimator. |
| `include/infer/backend.hpp`, `src/backend_scalar.cpp` | Abstract `ComputeBackend` interface + scalar FP32/BF16/F16 reference kernels (`rmsnorm`, `matmul`, split-half `rope`, numerically stable `softmax`, `swiglu`, causal `gqa_attention`). |
| `include/infer/profiler.hpp` | Allocation-free RAII scoped timer (`std::chrono::steady_clock`) reporting per-operator wall time, percentage share, call count, and average latency. |
| `include/infer/engine.hpp`, `src/engine.cpp` | Pre-allocated activation scratch buffers (zero heap allocation inside the token loop), prefill/decode orchestration, and greedy / nucleus (`top-p`) sampling. |
| `src/main.cpp` | CLI supporting generation, GGUF inspection, tokenizer debugging, profiling, and raw FP32 logit dumping. |
| `tests/test_suite.cpp` | Standalone C++20 unit test suite covering BF16/FP16 bit-casting, math kernels, RoPE norm invariance, GQA masking, BPE round-trips, and an in-memory synthetic Qwen3 GGUF forward pass. |
| `scripts/verify_pytorch.py` | Computes `KL(P_ref || P_engine)`, max/mean absolute logit error, cosine similarity, and top-1 agreement against HuggingFace/PyTorch. |
| `scripts/roofline.py` | First-principles Roofline decode model computing arithmetic intensity, hardware ridge point, and memory- vs. compute-bound token/s ceilings. |

---

## Key Engineering Design Decisions

1. **Zero-copy weight loading via virtual memory (`mmap`)**  
   Model weights are mapped directly into the process address space with `MAP_PRIVATE | PROT_READ` (or `FILE_MAP_READ` on Windows). Tensor views store non-owning pointers into the aligned GGUF data region, letting the OS kernel demand-page weights instead of duplicating gigabytes into userspace heap memory.

2. **Exact bit-level BF16/F16 decoding**  
   BF16 weights are widened to FP32 via a single left shift (`static_cast<uint32_t>(bits) << 16`) and `std::bit_cast<float>`, avoiding branchy software decoding while preserving full exponent range.

3. **Zero heap allocations on the hot inference path**  
   `InferenceEngine` pre-allocates all activation scratch buffers (`x`, `xb`, `q`, `k`, `v`, `attn_scores`, `gate`, `up`, `h`, `logits`, `top_p_buf`) once at startup. Every `forward_token()` call runs without dynamic memory allocation.

4. **Cache-friendly contiguous KV cache layout**  
   Keys and values are laid out as `[layer][pos][kv_head][head_dim]`. During single-token autoregressive decode, attention scans positions sequentially within one layer slice, keeping DRAM reads contiguous and minimizing TLB pressure.

5. **Swappable compute backend interface**  
   All math kernels sit behind `ComputeBackend`, decoupling Transformer orchestration from kernel optimization so future SIMD (AVX2/AVX-512), multithreaded, or quantized (`Q4_0`/`Q8_0`) backends drop in without touching `engine.cpp`.

---

## Roofline Performance Intuition

Single-batch autoregressive decode is dominated by streaming model weights from DRAM for every generated token. For a **0.6B-parameter BF16** model (2 bytes/param):

```bash
python3 scripts/roofline.py --params-b 0.6 --bytes-per-param 2 --mem-bw-gbs 50 --peak-gflops 120
```

```text
Weight footprint:      1.20 GB
FLOPs per decode step: 1.20 GFLOPs (batch=1)
Arithmetic intensity:  1.00 FLOP/byte
Hardware ridge point:  2.40 FLOP/byte
Regime:                MEMORY-BOUND
Memory ceiling:        41.67 tok/s
Compute ceiling:       100.00 tok/s
Attainable ceiling:    41.67 tok/s
```

Because arithmetic intensity (~1 FLOP/byte) sits well below a typical CPU ridge point, decode speed is gated by **memory bandwidth** rather than peak FLOPs — motivating quantization (`Q8_0` / `Q4_0`) and multi-threaded weight streaming in future iterations.

---

## Build

Requires a **C++20** compiler (`g++ >= 11`, `clang++ >= 13`, or MSVC 2022) and either **CMake >= 3.20** or **GNU Make**.

### Linux / macOS (CMake)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Windows (PowerShell + MinGW/WinLibs + Ninja)

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

### GNU Make (no CMake required)

```bash
make -j
make test
```

---

## Usage

### Inspect a GGUF Model & KV Cache Footprint

```bash
./build/cpuinfer --model models/Qwen3-0.6B-BF16.gguf --inspect --max-seq-len 2048
```

### Debug Tokenization

```bash
./build/cpuinfer --model models/Qwen3-0.6B-BF16.gguf --tokenize-only --prompt "The capital of France is"
```

### Generate Text with Per-Operator Profiling

```bash
./build/cpuinfer \
  --model models/Qwen3-0.6B-BF16.gguf \
  --prompt "The capital of France is" \
  --max-tokens 32 \
  --temp 0.0 \
  --profile
```

### Verify Against PyTorch (KL Divergence)

```bash
./build/cpuinfer \
  --model models/Qwen3-0.6B-BF16.gguf \
  --prompt "The capital of France is" \
  --max-tokens 1 \
  --dump-logits logits_cpp.bin

python3 scripts/verify_pytorch.py \
  --model Qwen/Qwen3-0.6B \
  --prompt "The capital of France is" \
  --logits logits_cpp.bin
```

---

## Roadmap

- [ ] AVX2 / FMA vectorized `matmul` and `rmsnorm` backend (`backend_avx2.cpp`)
- [ ] Multithreaded row-parallel matmul via `std::jthread` worker pool
- [ ] Block-quantized `Q8_0` and `Q4_0` dot-product kernels to reduce DRAM traffic by 2–4×
- [ ] Batched prefill (matrix-matrix GEMM) to push prefill into the compute-bound regime
- [ ] Paged / sliding-window KV cache for long-context serving

---

## Tests

The standalone test binary requires **no model download**:

```bash
./build/test_suite
```

```text
Running qwen3-cpu-infer unit test suite...
[PASS] bf16_fp16_conversion
[PASS] rmsnorm_softmax_swiglu
[PASS] matmul_f32_and_bf16
[PASS] rope_norm_preservation
[PASS] gqa_attention
[PASS] bpe_tokenizer_roundtrip
[PASS] synthetic_gguf_end_to_end

All 7 test suites passed.
```

---

## Acknowledgments

Built from first principles as a systems-engineering implementation inspired by Part 1 of Rivaan Ranawat's [*Inference Engineering* series (`cpuinfer`)](https://www.youtube.com/watch?v=ASsL_czEuLA). This repository is an independent clean-room C++20 implementation adding a cross-platform RAII `mmap` layer, contiguous KV caching, an allocation-free per-operator profiler, a Roofline model analyzer, PyTorch KL-divergence tooling, and an automated unit test suite.

## License

MIT — see [LICENSE](LICENSE).
