# CoT-KVGuard

Reference fake-quantization implementation for long-chain-of-thought KV cache experiments. The current adapter targets `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` only.

## Frozen 2.71-bit method

K channels are ranked by observed `mean(|Q|) × range(K)` within each KV head. A saved, disjoint long-range attention prior scales each head's mean-normalized channel scores by `0.30 + 0.70 × sqrt(head_mass / mean_head_mass)`. One global sort assigns the top 2% INT8, then INT4 and INT2 to reach 2.92 K data bits per element. At 512 generated tokens, prompt and early decoding Q statistics are mixed at 0.35/0.65, early K pages are refreshed once, and the map is frozen.

V channels are sorted by the corresponding output-projection column norms. Each 128-token page is divided into 16 tiles of 32 tokens by 32 channels. At page sealing, the write-time payload, block weight, and tile range select four INT4 tiles. The others use INT2, for 2.50 V data bits per element. The K/V data-bit average is 2.71. This is fake quantization: cache tensors stay in floating-point storage.

The saved prior in `artifacts/offline_head_prior.pt` has shape `[32, 8]`. Its reproducible generation is configured in `configs/offline_head_prior.json`; the config controls the model, calibration dataset and fields, sample count, seed, truncation, and output path. Rebuild it with:

```bash
python -m calib.build_offline_head_prior --config configs/offline_head_prior.json
```

The artifact stores both the tensor and metadata (dataset, seed, selected IDs, and geometry). The loader remains backward-compatible with the old tensor-only artifact. Model geometry is checked by `cot_kvguard/models.py`. Other model families can add an adapter and prior while preserving the quantization API.

## Environment

```bash
conda create -n cot-kvguard python=3.11 pip
conda activate cot-kvguard
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

The reference rollout uses PyTorch SDPA with GQA. FlashAttention is optional and is not required by this fake-quant path.

## Small AIME rollout

```bash
python -m cot_kvguard.evaluate --dataset aime2025 --ids 4 3 --seed 0 --max-new-tokens 32768 --output results/aime_smoke.json
```

The model and dataset are loaded by Hugging Face IDs, using the caller's `HF_HOME`. The output records predictions, completion length, and generated text. Historical seed-0 records are in `../KV-try/results/effectiveness/tier2a_cells/` and use temperature 0.6 and top-p 0.95.

## Memory and latency profiling

The `duo-attention` style profiling entry point is under `eval/efficiency`. It compares the same paged SDPA rollout with floating-point cache handling and CoT-KVGuard fake quantization. It reports peak allocated GPU memory, CUDA-event latency, and one synchronized end-to-end request time for each context length.

```bash
bash scripts/run_efficiency.sh
```

For a quick check, reduce the workload:

```bash
python -m bench.efficiency.benchmark_fake_quant \
  --context-lengths 2048 \
  --decode-tokens 8 \
  --warmup 0 \
  --steps 1 \
  --output-dir results/efficiency_smoke
```

The result is written to `results/efficiency/fake_quant_benchmark.json`. These numbers describe the reference fake-quant path. They do not represent a packed low-bit kernel because cache tensors remain floating point by design.

## Layout

- `cot_kvguard/cot_kvguard.py` implements K/V scoring and page fake quantization.
- `cot_kvguard/online_paged_quant.py` provides the page-delayed rollout entry point.
- `cot_kvguard/presets.py` locks the reported configuration.
- `cot_kvguard/models.py` defines model compatibility checks.
- `cot_kvguard/bench_datasets.py` loads and scores benchmarks.
- `artifacts/offline_head_prior.pt` contains the frozen head prior.
- `calib/build_offline_head_prior.py` generates the frozen prior from the configured calibration traces.
- `configs/offline_head_prior.json` is the reproducibility/configuration source of truth for that artifact.
- `eval/` holds quality/benchmark runners only (`run_bf16_math_dev`, `run_kivi_math_dev`, `build_math_dev128`).

The code is adapted from `KV-try/src`. Reported AIME results are single-seed direction checks. The 2.71-bit configuration has not received a full component ablation.

## Experimental accelerated inference (RTX 5090)

Reuse `artifacts/offline_head_prior.pt` in the existing BlockPack environment:

```bash
conda activate BlockPack
python -m cot_kvguard.evaluate --dataset aime2025 --ids 4 --max-new-tokens 640 \
  --kernel-backend triton_graph --output results/aime_accelerated.json
```

`torch` is the reference backend. `triton` fuses mixed K and selected V quantization
and keeps calibration statistics on GPU. `triton_split` additionally replaces
single-query attention with parallel GQA Tensor Core attention; its faster kernel
can still lose end-to-end performance to Python/launch overhead. `triton_graph`
captures model decode to remove that overhead, using device-side sequence lengths.
It currently accelerates unpadded single-row generation without attention-hit
tracking; calibration steps and unsupported batches use eager execution. Cache
allocation changes trigger recapture. Page sealing and sampling stay outside the
graph. First-use compilation and graph capture add startup cost.

These inference modes preserve the existing quantization policy and **retain BF16
cache storage**. The standalone fused INT2/INT4 packed attention kernel is available
through `packed_sdpa(..., backend="triton")`; full heterogeneous packed-cache
inference is not implemented by these modes. Do not interpret their speedups as
2.71-bit physical KV memory savings.

Reproduce numerical gates and timings:

```bash
python -m tests.gates.optimized_kernel_gate
python -m tests.gates.graph_decode_gate
python -m bench.efficiency.benchmark_optimized_kernels
python -m bench.efficiency.benchmark_optimized_rollout --backend triton_graph \
  --context-lengths 2048 8192 --decode-tokens 640 --steps 3 \
  --output results/optimized_rollout_graph.json
```

The request benchmark uses the real 8B model, synthetic input tokens, greedy decode
and disabled EOS to hold work constant. It includes prefill, calibration, page
quantization, sampling, graph construction and cleanup; model loading and initial
JIT warmup are excluded. Runs alternate backend order and report all samples,
median wall time, peak allocated memory and token agreement. Kernel graph timings
exclude Python/allocation overhead and must not be reported as request speedups.
The regression gates cover exact quantization, non-contiguous pages, non-default
streams, suffix causal masking, dynamic lengths, graph cache growth and page edits.

Measured on RTX 5090 / BlockPack (PyTorch 2.11.0+cu128), 640 generated tokens,
three measured requests per backend after warmup:

| Input tokens | Reference request | Graph request | Speedup | Generated tokens |
| --- | ---: | ---: | ---: | --- |
| 2048 | 11.032 s | 8.518 s | 1.295x | identical |
| 8192 | 14.632 s | 11.456 s | 1.277x | identical |

Raw samples are in `results/optimized_rollout_graph.json` (locally generated,
ignored by Git). Exact quantization gates passed across five seeds, including
constant and tiny-magnitude inputs. The graph growth/edit gate passed 25
teacher-forced steps with maximum BF16 logit difference 0.013671875 on a small
random Llama. Token agreement on these synthetic requests is not an AIME quality
evaluation. No claim of optimality or fully packed end-to-end inference is made.
