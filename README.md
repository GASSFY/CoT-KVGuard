# CoT-KVGuard

CoT-KVGuard studies how to allocate a fixed KV-cache bit budget across attention heads and channels during long reasoning. The AIME experiments use DeepSeek-R1-Distill-Llama-8B and DeepSeek-R1-Distill-Qwen-7B.

## Experiment map

| Question | Entry points |
|---|---|
| How does head assignment affect attention error at fixed precision counts? | [Routing audit](calib/routing_audit.py), [fixed-history replay](calib/precision_horizon.py), [Qwen replay](calib/freeze_cross.py) |
| Does historical retrieval change across decoding stages? | [Window comparisons](calib/demand_drift.py), [summary](eval/demand_summary.py) |
| Does restricting the prior to distant keys help? | [All sealed pages](calib/sealed_prior.py), [paired ablations](eval/nonbaseline_audit.py) |
| How do head weighting, channel normalization and K/V budgets affect answers? | [AIME runner](eval/aime_round1.py), [policy configuration](eval/kvguard_policy.py), [MixKVQ reproduction](eval/aime_mix248.py) |
| What are the storage and latency costs of the packed cache? | [Serving benchmark](bench/efficiency/stream_rollout.py), [calibration](bench/efficiency/refresh_stream.py), [packed attention](cot_kvguard/kernels/mixed_stream.py) |

## Setup

Run modules from the repository root. Model weights and datasets use the Hugging Face cache configured by `HF_HOME`. The Triton tests require a compatible NVIDIA GPU.

```bash
conda create -n cot-kvguard python=3.11 pip
conda activate cot-kvguard
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
```

## Quality experiments

The [main policy](cot_kvguard/presets.py) uses the **all-sealed-page prior**. Calibration measures attention to all complete historical pages, excluding the first 32 sink tokens and the unfinished tail. Each KV head receives weight `0.30 + 0.70 × sqrt(mass / mean_mass)`. Within a head, channel scores use mean absolute prompt Q multiplied by the mean page-wise K range, divided by the head's mean score. The K map is committed at the last full page boundary within 512 generated tokens. Global ranking selects INT2, INT4 and INT8 channels. V uses four INT4 and twelve INT2 tiles per page.

The target is **2.4765625 data bits** per element (K 2.453125, V 2.5), excluding metadata, the sink and the unsealed tail. Packed capacity includes padding and is measured separately.

Build the Llama prior with `python -m calib.sealed_prior`. Accuracy and packed timing both load `results/freeze/sealed.pt`. The bundled [long-range prior](artifacts/offline_head_prior.pt) supplies the calibration trace IDs and a reference for the long-range control. Its [calibration configuration](configs/offline_head_prior.json) specifies the dataset. For Qwen, run `python -m calib.freeze_cross --sealed-only` after the Qwen replay to generate `results/freeze/qwen_sealed.pt`.

Historical labels in ablation outputs are preserved. `sealed` is the main prior. `e01` uses the long-range prior with prompt Q. `e11` also incorporates decode Q. The original rotated-head and partial-normalization controls derive from the long-range configuration. Comparisons against the all-sealed policy can change more than one factor.

The [queue](eval/aime_watch.py) runs one GPU worker at a time within a round. Round 1 establishes the AIME manifest. Later rounds reuse that manifest. The cross-model round additionally needs the sealed-page and Qwen priors. The [audit](eval/nonbaseline_audit.py) pairs by question and verifies protocol metadata. Retain both directions of effect and report incomplete runs separately. The audit requires local experiment outputs.

### Llama baseline table

The [fixed manifest](data/baseline_100.json) lists 60 AIME 2025–26 questions and 100 questions each from MATH-500, GPQA Diamond and LiveCodeBench. The runs use seed 1, batch size 1, temperature 0.6 and top-p 0.95. Generation is capped at 32,768 tokens for AIME and 16,384 elsewhere.

| Output | Reproduction code |
|---|---|
| Fixed question IDs and prompt hashes | [Full manifest](eval/baseline_manifest.py) and [subset selection](eval/baseline_subset.py) |
| BF16, MixKVQ and the all-sealed-page policy | [Generation](eval/llama_baseline.py) and [scoring](eval/llama_scores.py) |
| Kitty and KIVI-style 3-bit comparisons | [MATH](eval/math_candidates.py), [remaining datasets](eval/extra_candidates.py) and [Kitty adapter](eval/kitty_matched.py) |

Generation outputs are local. The baseline runner reuses AIME records from round 4 and the cross-model round. The candidate runners check their inputs against all three baseline methods and require their scores for paired reports. The Kitty adapter expects a sibling `../Kitty` checkout. The scoring environment uses Math-Verify and a Linux-specific isolated LiveCodeBench runner.

## Verification and performance

| Check | Module |
|---|---|
| Attention KL decomposition and preservation of tier counts | `tests.test_routing_audit` |
| Calibration boundary and V policy against rollout callbacks | `tests.test_policy_bridge` |
| Batched packing and separate K/V writes | `tests.test_prefill_batch` |
| Packed attention with varying tail lengths | `tests.test_mixed_stream` |
| Attention before and after calibration on both head layouts | `tests.test_refresh_attention` |

CPU checks from the repository root

```bash
python -m tests.test_policy_bridge
python -m tests.test_prefill_batch
python -c 'from tests import test_routing_audit as t; t.test_attention_chain_and_shift(); t.test_preserve_tiers()'
```

### Packed timing and memory

Generate the round 1 BF16 completion at `results/aime60_round1/bf16/aime2025_1.json` and build the Llama prior first. On an idle NVIDIA GPU, run the [timing script](scripts/benchmark_sealed.sh) from the activated environment.

```bash
bash scripts/benchmark_sealed.sh
```

This runs GPU consistency checks and five measured requests per mode at 8K, 16K and 32K context, plus 32 sink tokens. Each request repeats the same source text and generates 2,048 greedy decode steps after prefill. Wall time includes prefill, packing, calibration and decoding. Model loading and CUDA graph capture are excluded. The accuracy experiments use stochastic generation with simulated quantization.

The [summary](eval/kernel_summary.py) compares `refresh` (all sealed) with `long_range` (same packed implementation, different prior) and the faster of two BF16 configurations at each length. It reports request latency, throughput, resident KV capacity, temporary calibration storage and peak allocated GPU memory. Results are written to `results/system/sealed_248/summary.md`. Earlier timing files are kept separate. The [ablation audit](eval/nonbaseline_audit.py) writes a local report under `paper/`.

The optional [budget transfer](calib/budget_transfer.py) and [precision concentration](calib/precision_concentration.py) diagnostics require the external trace pack `../KV-try/results/effectiveness/ref_packs_24.pt`. That file is not distributed with the repository. [Regression checks](validation/) cover graph decoding, integer caches and model integration.
