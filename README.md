# qwen3-cpu-infer
 
A Qwen3 inference engine in C++20 that runs on the CPU. It loads a GGUF file, tokenizes a prompt and generates text. There are no runtime dependencies.
 
I wrote this to understand what really happens when an LLM generates a token: where the time goes, why decode is limited by memory, and what it takes to make it faster. I started from Part 1 of Rivaan Ranawat's [Inference Engineering series](https://www.youtube.com/watch?v=ASsL_czEuLA), then wrote my own version and added the things I wanted to learn from: an mmap loader, a KV cache, a per-operator profiler, a roofline script, and a logit comparison against PyTorch.
 
Right now it is correct but slow. It is scalar and single-threaded, and making it fast is the next part of the project.
 
## How it fits together
 
Loading and the generation loop:
 
```mermaid
flowchart LR
    A["model.gguf"] -->|"mmap"| B["GGUF parser"]
    B --> C["Tokenizer"]
    B --> D["Model<br/>(tensor views into the file)"]
    P["prompt"] --> C
    C -->|"token IDs"| E["forward_token()<br/>one token, one position"]
    D --> E
    E <-->|"read and append K,V"| F["KV cache"]
    E -->|"logits"| S["Sampler<br/>(greedy / top-p)"]
    S -->|"next token"| E
    S -->|"text"| O["output"]
```
 
One decoder layer inside `forward_token()`. The names in the boxes are the ones `--profile` reports:
 
```mermaid
flowchart TD
    X["x (residual stream)"] --> N1["RMSNorm"]
    N1 --> QKV["Q, K, V matmuls"]
    QKV --> QKN["QK-Norm<br/>(per head)"]
    QKN --> R["RoPE on Q and K"]
    R --> W["write K, V to cache"]
    W --> A["GQA attention<br/>over positions 0..pos"]
    A --> O["output matmul"]
    O --> ADD1(("+"))
    X --> ADD1
    ADD1 --> N2["RMSNorm"]
    N2 --> GU["gate and up matmuls"]
    GU --> SW["SwiGLU"]
    SW --> DN["down matmul"]
    DN --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> Y["x for the next layer"]
```
 
After the last layer: final RMSNorm, then the LM head matmul gives the logits. That matmul is over the whole vocabulary, so it's one of the biggest single costs per token.
 
## Results
 
I'll fill these in from real runs. Nothing here is estimated.
 
Correctness on Qwen3-0.6B-BF16, prompt "The capital of France is", compared with HuggingFace in FP32:
 
| Metric | Value |
| --- | --- |
| KL(ref \|\| engine) | TODO |
| Max abs logit diff | TODO |
| Top-1 match | TODO |
 
Speed on (CPU model, cores, measured memory bandwidth):
 
| Version | Decode tok/s | Share of roofline ceiling |
| --- | --- | --- |
| Scalar (now) | TODO | TODO |
| Threaded | TODO | TODO |
| AVX2/FMA | TODO | TODO |
| Q8_0 | TODO | TODO |
 
Per-operator profile of the scalar build: TODO (paste the `--profile` output).
 
## What it does
 
- Loads weights with mmap, so tensors point straight into the file instead of being copied. The GGUF parser handles v2 and v3 and checks bounds as it reads.
- Tokenizes with byte-level BPE, using the vocab and merges stored in the GGUF.
- Runs the Qwen3 forward pass: RMSNorm, QK-Norm on each head, RoPE, grouped-query attention, SwiGLU, and tied embeddings.
- Keeps the KV cache in one contiguous buffer laid out as `[layer][pos][kv_head][head_dim]`.
- Samples greedily or with top-p.
- Reads F32, BF16 and F16 weights.
- Times each operator and prints a breakdown with `--profile`.
- Puts all the math behind a `ComputeBackend` interface, so I can swap in faster kernels without touching the engine.
- Allocates its activation buffers once at startup, so `forward_token()` doesn't allocate.
 
## Why decode is limited by memory
 
When you generate one token at a time, the whole model has to be read from RAM for every token, and each weight is used for roughly one multiply-add. That is about 1 FLOP per byte for BF16, which is far less work per byte than a CPU can do. So tokens per second is capped by memory bandwidth, not by compute.
 
`scripts/roofline.py` turns that into a ceiling. These numbers are only an example, so use your own machine's:
 
```bash
python3 scripts/roofline.py --params-b 0.6 --bytes-per-param 2 --mem-bw-gbs 50 --peak-gflops 120
# memory ceiling: 41.67 tok/s
```
 
That is the reason for the order of the roadmap. Threads come first, to use all the memory bandwidth. Quantization comes after, to read fewer bytes per token.
 
## Building and running
 
You need a C++20 compiler (g++ 11+, clang 13+ or MSVC 2022) and either CMake 3.20+ or GNU Make.
 
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
# or just: make -j
```
 
Download a Qwen3 GGUF in F32, BF16 or F16, then:
 
```bash
# model info and KV cache size
./build/cpuinfer --model models/Qwen3-0.6B-BF16.gguf --inspect --max-seq-len 2048
 
# generate text with a profile
./build/cpuinfer --model models/Qwen3-0.6B-BF16.gguf \
  --prompt "The capital of France is" --max-tokens 32 --temp 0.0 --profile
 
# see how a prompt gets tokenized
./build/cpuinfer --model models/Qwen3-0.6B-BF16.gguf --tokenize-only --prompt "Hello world"
```
 
### Checking against PyTorch
 
```bash
./build/cpuinfer --model models/Qwen3-0.6B-BF16.gguf \
  --prompt "The capital of France is" --max-tokens 1 --dump-logits logits_cpp.bin
 
python3 scripts/verify_pytorch.py --model Qwen/Qwen3-0.6B \
  --prompt "The capital of France is" --logits logits_cpp.bin
```
 
This needs `torch`, `transformers` and `numpy`. It reports KL divergence, max and mean logit error, cosine similarity and whether the top token matches.
 
### Tests
 
The unit tests don't need a model. One of them builds a tiny Qwen3 GGUF in memory and runs a full forward pass. The others cover BF16/F16 conversion, the math kernels, RoPE, attention masking and tokenizer round-trips.
 
```bash
make test
```
 
## What's missing
 
- It's slow. Everything is scalar and single-threaded, and BF16 is converted one element at a time.
- Prefill feeds the prompt one token at a time. There's no batched version yet.
- The tokenizer's pre-splitting is something I wrote by hand, not Qwen's real regex. It matches on simple prompts but can differ from HuggingFace on contractions, odd punctuation and some unicode. The PyTorch check uses my token IDs, so stick to simple prompts or compare the IDs first.
- Quantized GGUF files (Q4, Q8) are rejected.
- With temperature above 0, sampling sorts the whole vocabulary on every step.
- I've only tested it on Qwen3-0.6B.
 
## Roadmap
 
In the order I plan to do them, measuring after each one:
 
1. Multithreaded matmul, to saturate memory bandwidth
2. AVX2/FMA kernels for matmul and RMSNorm
3. Q8_0 weights, to halve the bytes read per token
4. Batched prefill
5. The exact Qwen pre-tokenizer regex
6. Partial sort for top-p
 
## Layout
 
```
include/infer/   headers
src/             implementation and the CLI (main.cpp)
tests/           unit tests
scripts/         verify_pytorch.py, roofline.py
```
 
## License
 
MIT. See [LICENSE](LICENSE).
 
