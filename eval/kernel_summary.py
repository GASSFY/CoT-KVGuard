"""Summarize only matching, complete all-sealed system measurements."""
import hashlib
import json
from pathlib import Path
from cot_kvguard.presets import SEALED_PRIOR, LONG_RANGE_CONTROL, sealed_248

ROOT = Path('results/system/sealed_248')
LENGTHS = (8192, 16384, 32768)


def report(root=ROOT):
    cfg = sealed_248()
    lines = ['# Llama-8B · all sealed pages · 2.4765625 data bits', '',
             'Batch 1, warmed CUDA graphs, 2048 greedy decode steps, median of five requests. '
             'Input includes the 32-token sink. BF16 uses the higher median request throughput.', '',
             '|Input|Method|Request ms|Prefill ms|Decode tok/s|Request tok/s|KV MiB|Staging MiB|Peak MiB|',
             '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    notes = []
    identity = None
    for length in LENGTHS:
        file = root / f'calibrated_{length}.json'
        if not file.exists():
            notes.append(f'{length} pending')
            continue
        x = json.loads(file.read_text())
        assert x['policy'] == cfg.name and x['prior_sha256'] == hashlib.sha256(SEALED_PRIOR.read_bytes()).hexdigest()
        assert x['control_sha256'] == hashlib.sha256(LONG_RANGE_CONTROL.read_bytes()).hexdigest()
        assert (x['k_bits'], x['v_bits'], x['layers'], x['decode_steps'], x['alpha'], x['chunk']) == (2.453125, 2.5, 32, 2048, 1, 4)
        assert x['calibration']['refresh'] == 'tcal_refresh_512'
        key = (x['gpu'], x['model'], x['source_sha256'])
        if identity is None:
            identity = key
        assert key == identity
        rows = {r['mode']:r for r in x['rows'] if r['context']==length+32 and len(r['samples'])==5}
        if not {'bf16','bf16_128','refresh','long_range'} <= rows.keys():
            notes.append(f'{length} incomplete')
            continue
        base = max(('bf16','bf16_128'), key=lambda k:rows[k]['medians']['request_tps'])
        for mode, label in [(base, base), ('long_range','Long-range control'), ('refresh','All sealed')]:
            row = rows[mode]
            if mode != base:
                assert row['prior_kind'] == ('all_sealed' if mode=='refresh' else 'long_range')
                assert row['measured_k_bits'] == cfg.k_target_bits
            fields = ('request_ms','prefill_ms','decode_tps','request_tps','cache_mib','staging_mib','peak_mib')
            values = '|'.join(f"{row['medians'][k]:.3f}" for k in fields)
            lines.append(f'|{length+32}|{label}|{values}|')
        for ref in ('long_range',base):
            def delta(metric):
                return 100*(rows['refresh']['medians'][metric]/rows[ref]['medians'][metric]-1)
            notes.append(f"{length+32} all sealed vs {ref}, request latency {delta('request_ms'):+.2f}%, throughput {delta('request_tps'):+.2f}%")
    if identity:
        lines.insert(2, f'GPU {identity[0]}\n')
    if not (root/'verified').exists():
        notes.append('GPU checks pending')
    out = root/'summary.md'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines+['']+notes)+'\n')
    tmp.replace(out)


if __name__=='__main__':
    report()
