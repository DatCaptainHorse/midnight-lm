# midnight_lm

Zero-dependency Rust experiment exploring a CPU-native byte-level language model:

- **L3-resident 1.58-bit ternary core** (`{-1, 0, +1}` packed 2 bits/weight, AVX2 `VPSIGNB` inference, looped middle stack, O(1) gated linear recurrence + causal conv + SwiGLU).
- **RAM-resident learned n-gram embedding bank** (`[2, 3, 4, 6]` byte context hashes, sparse row-wise AdaGrad updates).
- **RAM-resident TAGE context table** (geometric `[1..16]` byte tagged hash tables, zero-backprop online updates, entropy-gated early exit).
- **Manual BPTT trainer** in pure Rust with tiled AVX2+FMA batched GEMM, STE `fp32` shadow weights, and multi-threaded data-parallel AdamW.

Scalar fallbacks exist for non-AVX2 targets.

## Benchmarks (Ryzen 9 5950X)

### Inference: 10.76M params, 6 effective layers, single core (`taskset -c 0`)

| Mode | Weight size | Speed (1T) | Cache misses (`perf stat`) | IPC |
| :--- | ---: | ---: | ---: | ---: |
| Dense `fp32` (AVX2 FMA) | 41.05 MB | 621.7 B/s | 345,384,076 | 0.68 |
| Ternary `VPSIGNB` | 3.62 MB | 2,902.7 B/s | 6,921,065 | 3.46 |

### Held-out validation on TinyStories (2.10M core, 250 steps, 32 KB val split)

| Setup | Val BPB | Core size | Speed (1T) |
| :--- | ---: | ---: | ---: |
| Pure RAM TAGE (64 MB RAM, 3.1s fit) | 2.068 | 0.00 MB | ~1.5M+ B/s |
| Dense `fp32` looped core | 1.574 | 8.02 MB | 7,317 B/s |
| Ternary 1.58-bit core | 1.625 | 1.02 MB | 12,678 B/s |
| Ternary core + RAM TAGE | 1.346 | 1.02 MB | 12,443 B/s |

### Scaled run (6.11M core / 2.25 MB packed + 24 MB n-gram RAM + 64 MB TAGE RAM)

2,500 steps (~26.6 min on 16 cores, `seq_len=256`, `batch=16`, 9.77 MB seen):

- Held-out val BPB: `1.017` (`1.110` without TAGE)
- Single-core inference: `4,695 B/s` (`3.60 IPC` under `perf stat`, 0.06s cold load)

## Build and test

```bash
cargo test --release
cargo build --release
```

Note: `.cargo/config.toml` sets `-C target-cpu=native`. For portable AVX2+FMA binaries across older x86_64 CPUs:

```bash
RUSTFLAGS="-C target-cpu=haswell" cargo build --release
```

## Usage

Grab a plain-text dataset (for example TinyShakespeare or TinyStories):

```bash
mkdir -p data
curl -fL -o data/shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

Run benchmarks or train:

```bash
# Kernel microbenchmark (fp32 vs VPSIGNB ternary)
./target/release/midnight_lm bench-kernels

# L3 residency inference benchmark
taskset -c 0 ./target/release/midnight_lm bench-infer ternary 512 1024 2 2 500

# Train and save a checkpoint
./target/release/midnight_lm train \
  --data data/shakespeare.txt \
  --steps 1000 \
  --d-model 256 --d-ff 512 \
  --ngram-mb 32 --tage-mb 64 \
  --out checkpoints/shakespeare.mlm

# Generate (omit --prompt for interactive mode)
./target/release/midnight_lm generate checkpoints/shakespeare.mlm \
  --prompt "ROMEO:" --len 400 --dynamic-loop
```

## License

MIT
