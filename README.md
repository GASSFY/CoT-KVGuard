# CoT-KVGuard

Reference fake-quantization implementation for long-chain-of-thought KV cache experiments. The current adapter targets `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` only.

## Frozen 2.71-bit method

K channels are ranked by observed `mean(|Q|) × range(K)` within each KV head. A saved, disjoint long-range attention prior scales each head's mean-normalized channel scores by `0.30 + 0.70 × sqrt(head_mass / mean_head_mass)`. One global sort assigns the top 2% INT8, then INT4 and INT2 to reach 2.92 K data bits per element. At 512 generated tokens, prompt and early decoding Q statistics are mixed at 0.35/0.65, early K pages are refreshed once, and the map is frozen.

V channels are sorted by the corresponding output-projection column norms. Each 128-token page is divided into 16 tiles of 32 tokens by 32 channels. At page sealing, the write-time payload, block weight, and tile range select four INT4 tiles. The others use INT2, for 2.50 V data bits per element. The K/V data-bit average is 2.71. This is fake quantization: cache tensors stay in floating-point storage.

The saved prior in `artifacts/offline_head_prior.pt` has shape `[32, 8]` and was produced from two calibration trajectories disjoint from the AIME evaluation sets. Model geometry is checked by `cot_kvguard/models.py`. Other model families can add an adapter and prior while preserving the quantization API.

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
python -m eval.efficiency.benchmark_fake_quant \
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

The code is adapted from `KV-try/src`. Reported AIME results are single-seed direction checks. The 2.71-bit configuration has not received a full component ablation.
