# Run Muse-Glimmer-1.5-30B Locally on an NVIDIA RTX 5090 (EXL3 4bpw + 1M Context + Vision + DFlash2)

Turnkey Linux CUDA serving recipe for **`Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg`** — a uniform 4.00 bpw EXL3 (`mcg` codebook) quantization of Muse-Glimmer-1.5-30B running on a **single 32 GB NVIDIA RTX 5090 (`sm_120`)** with the **full 1,048,576 (1M) verbatim BF16 KV context**, **50-layer host-streamed CUDA ViT vision (`--vision`, 0 permanent VRAM)**, **DFlash2 block-16 tree speculative decoding**, **native ATEM tool-call grammar**, and **mapped host embeddings** via [TensorFold PR #11056](https://github.com/ashhart/TensorFold/pull/11056).

It serves a local OpenAI-compatible API (`127.0.0.1:8888` keyless, or `0.0.0.0` with `API_KEY=...`) with vision, tool calling (`5/5` including `required` and `named/thinking`), structured outputs (`18/18` obey, `12/12` drafted == plain exact), and toggleable reasoning — delivering **171.5 tok/s** average DFlash2 drafting (**3.18×** over plain **54.0 tok/s**, **307.6 tok/s / 5.71×** structured, **4/4 bit-exact greedy parity**), **10/10 thinking logic**, **6/6 vision**, and **0.23s warm TTFT at 29K context**.

## At a Glance

| | |
|---|---|
| **Model Weights** | [BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg) @ `b2480ded3de7` (~21 GB on disk) |
| **DFlash2 Drafter** | [meta-models/Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) @ `1966a87abdb3` (~1.63 GiB VRAM) |
| **Engine Commit** | [TensorFold PR #11056 (`bcdb40edb8`)](https://github.com/ashhart/TensorFold/pull/11056) (CUDA `sm_120`) |
| **Hardware Needed** | **1× NVIDIA RTX 5090 (32 GB VRAM)** + 32 GB+ host RAM (for mapped embeddings + 24 GiB host prefix cache) |
| **VRAM Footprint** | **31,082 / 32,607 MiB** (1,090 MiB free) with **1,048,576 verbatim BF16 KV** + EXL3 4bpw + DFlash2 + Vision |
| **Decode Speed** | **171.5 tok/s** drafted vs **54.0 tok/s** plain (**3.18×**; **307.6 tok/s / 5.71×** structured), **4/4 bit-exact greedy parity** |
| **Prefill Speed** | **2,728 tok/s** @ 3K (1.13s) → **2,495 tok/s** @ 29K (11.65s cold; **0.23s** warm turn 2 via 24 GiB host cache) |
| **Quality Gates** | **10/10 (100%)** thinking logic · **9/10** 0-thought logic · **6/6 (100%)** vision · **18/18** structured (**12/12** exact parity) · **5/5** tools |
| **Zero-Thought Mode** | Bundled [`templates/chat_template_nothink.jinja`](templates/chat_template_nothink.jinja) closes an empty `to=self` block when `enable_thinking=false` (0 hidden thought tokens while preserving tools and opt-in `enable_thinking=true`) |
| **Sibling Recipe** | [Apple Silicon M5 Ultra Metal recipe](https://github.com/BobClawblaw/muse-glimmer-15-30b-exl3-m5-ultra) |

---

## Quickstart

### Prerequisites
- **GPU:** 1× NVIDIA RTX 5090 (32 GB VRAM, `sm_120`; set `SM=121` for DGX Spark GB10).
- **Tools:** CUDA Toolkit (`nvcc` 12.8+ / 13.x), Zig `0.17.0`, `cmake`, and Python 3.11+ with `huggingface_hub`.

### Start the Server
```bash
git clone https://github.com/cantkow/muse-glimmer-15-30b-exl3-5090.git
cd muse-glimmer-15-30b-exl3-5090

# 1. Optional dry-run to inspect the resolved serve command (no downloads or GPU usage)
python3 -m cuda validate

# 2. Download pinned EXL3 4bpw + DFlash2 snapshots, build TensorFold CUDA, and start on 127.0.0.1:8888
python3 -m cuda up

# 3. Check status, send a test prompt, view logs, or stop
python3 -m cuda status
python3 -m cuda chat "Explain why FP32 accumulation matters in low-precision GPU matrix multiplication."
python3 -m cuda chat --thinking "How many crossings for a 2-item river puzzle?"
python3 -m cuda logs -n 50
python3 -m cuda down
```

### Presets & Overrides
- **Default:** `1048576` (1M) verbatim BF16 KV context, `1` stream, `--vision`, DFlash2 tree drafting, `--no-thinking` with `templates/chat_template_nothink.jinja`, `--temperature 0.3`, `--prompt-cache-gib 24`, `127.0.0.1:8888`.
- **LAN bind (zero-trust bind policy requires an API key):** `HOST=0.0.0.0 API_KEY=apikey python3 -m cuda up`
- **Custom port:** `PORT=30000 python3 -m cuda up`
- **Default thinking on (stock checkpoint template):** `THINKING=true CHAT_TEMPLATE="" python3 -m cuda up`
- **Plain reference decode (no drafts):** `PROFILE=reference python3 -m cuda up`
- **Lower host RAM footprint (e.g. 32 GB RAM host):** `PROMPT_CACHE_GIB=4 python3 -m cuda up`

---

## Verified Benchmarks (`recipe-harness` Logic Qualification Gate)

Measured on 1× NVIDIA RTX 5090 (32 GB) with `recipe-harness logic` (`tensorfold-native` `859b7d3680`, 1,048,576 verbatim BF16 KV, DFlash2 block-16 tree drafting, 50-layer CUDA ViT vision, `chat_template_nothink.jinja`):

### 10-Question Logic Gate (Thinking Off vs Thinking On)

- **Thinking Off** (`max_tokens=16,384`): **9/10 (90.0%)** | **192.7 tok/s** | 2,030 completion tokens | 10.5s total | **0 reasoning chars** | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **191.9 tok/s** | 12,602 completion tokens | 43,154 reasoning chars | 65.7s total | 0 truncated | 0 leaks

| # | Question | Dimension | Want | Thinking Off | Thinking On | Delta |
|---:|---|---|---:|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **FAIL** (`5`, 92.1 tok/s, 1.31s, 121 tok) | **PASS** (`3`, 152.1 tok/s, 16.70s, 2,540 tok) | **+thinking fixed** |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 153.9 tok/s, 1.10s, 169 tok) | **PASS** (`C`, 190.2 tok/s, 5.16s, 981 tok) | both pass |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 198.8 tok/s, 1.37s, 273 tok) | **PASS** (`Bob`, 202.9 tok/s, 6.08s, 1,233 tok) | both pass |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 179.8 tok/s, 0.85s, 153 tok) | **PASS** (`Delta`, 195.2 tok/s, 4.72s, 922 tok) | both pass |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 207.3 tok/s, 0.63s, 131 tok) | **PASS** (`25`, 231.3 tok/s, 2.56s, 593 tok) | both pass |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 274.9 tok/s, 0.86s, 237 tok) | **PASS** (`23`, 290.9 tok/s, 3.29s, 956 tok) | both pass |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 253.1 tok/s, 1.23s, 311 tok) | **PASS** (`68`, 289.5 tok/s, 4.03s, 1,167 tok) | both pass |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 155.3 tok/s, 1.08s, 167 tok) | **PASS** (`21`, 167.7 tok/s, 15.53s, 2,605 tok) | both pass |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 242.6 tok/s, 1.38s, 335 tok) | **PASS** (`58`, 212.6 tok/s, 4.05s, 861 tok) | both pass |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 184.5 tok/s, 0.72s, 133 tok) | **PASS** (`100`, 210.4 tok/s, 3.54s, 744 tok) | both pass |

### Speculative Decoding (DFlash2 Block-16 Tree vs Undrafted)

- **Overall:** Drafted **171.5 tok/s** vs Undrafted **54.0 tok/s** (**3.18×** speedup) | **Greedy parity 4/4 EXACT**

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | Greedy Parity |
|---|---:|---:|---:|---|
| `prose` | 110.0 | 54.0 | **2.04×** | **EXACT** |
| `code` | 144.5 | 54.0 | **2.68×** | **EXACT** |
| `structured` | 307.6 | 53.9 | **5.71×** | **EXACT** |
| `list` | 124.0 | 53.9 | **2.30×** | **EXACT** |

### Capabilities, Vision & Long-Context Prefill

| Check | Result |
|---|---|
| **Structured Output** | **18/18 obey**, **drafted == plain 12/12 exact**, bad regex → `400` |
| **Tools** | **5/5 PASS** (`auto`, `required`, `named`, `named/thinking`, `named/stream`) via native ATEM tool-call grammar |
| **Vision (6-case offline)** | **6/6 (100%) PASS** (`color-shape`, `ocr-code`, `object-count`, `spatial-layout`, `multi-image-compare`, `chart-bar-max`; 0.42–0.75s warm) |
| **1920×1080 High-Res OCR** | **PASS** (`VISION-OK-9073` / `NOTHINK-9073`, 0.09s decode, runs cleanly after 29K prefill with 1M KV active) |
| **Cold Prefill Scaling** | **2,728 tok/s** @ 3K (1.13s) · **2,669 tok/s** @ 12K (4.50s) · **2,543 tok/s** @ 24K (9.43s) · **2,495 tok/s** @ 29K (11.65s) |
| **Warm 29K Turn 2** | **0.234s TTFT** (29,064 tokens resumed from 24 GiB host prefix cache) |
| **Needle-in-a-Haystack** | Verified exact recall at **3K, 12K, 24K, 29K, 64K, and 256K** |

## How It Fits 1M Context + Vision in 32 GB

- **Mapped host embeddings:** `embed_tokens` (2.51 GiB BF16) is pinned in zero-copy mapped host memory (`HostBuffer.allocMapped`), keeping it completely out of VRAM with negligible per-token lookup overhead.
- **Host-streamed 50-layer CUDA ViT:** Vision weights stay mmap'd in host RAM (0 permanent VRAM); a single layer slab + transient scratch are allocated only during image encoding and immediately freed.
- **Transient EXL3 prefill slab:** On prefill chunks `> 128` rows, EXL3 trellis weights unpack once per 1,024-row chunk into a lazily allocated ~370 MiB slab for `cuBLASLt` FP16×FP16→FP32 Tensor-Core GEMM + exact 128-pt FWHT epilogue, and the slab is released before ViT vision encoding.
- **Exact 0-ULP decode & tree verify:** All `<= 128`-row passes stay on `cuda.exl3.Dense` (PDL + CUDA Graphs) with uniform 16-row Split-KV attention (`64` full / `8` sliding splits) and bit-exact tree RoPE/attention reductions.

## License

- Recipe orchestrator, templates, tests, and documentation: **MIT** ([LICENSE](LICENSE))
- TensorFold engine & Muse-Glimmer-1.5 weights / drafter: **Apache-2.0** ([NOTICE](NOTICE), [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt))
