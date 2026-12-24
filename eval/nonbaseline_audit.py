"""Read-only CPU audit of AIME ablations. Run python -m eval.nonbaseline_audit."""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
OUT = ROOT / 'paper/全历史先验消融.md'
GROUPS = {
    '全历史先验': ['cross/sealed_seed0', 'cross/sealed_seed1', 'qwen_sealed/qwen_sealed_seed0'],
    '远距先验 E01': ['2/e01_248', '4/e01_seed1', 'cross/qwen_e01_seed0'],
    '去归一化': ['absolute/abs_seed0', 'absolute/abs_seed1', 'cross/qwen_abs_seed0'],
    '部分归一化': ['partial/half_seed0', 'partial/half_seed1', 'partial/qwen_half_seed0'],
    'MixKVQ 复现': ['1/mix248', '4/mix_seed1', 'cross/qwen_mix_seed0'],
    '无头先验 E00': ['2/e00_248', 'cross/uniform_seed1'],
    'Decode Q 无头先验 E10': ['2/e10_248'],
    'Decode Q 有头先验 E11': ['1/e11_248'],
    '层内错配': ['4/perm_e01'],
    '失真先验': ['3/dist_e01/dist_e01'],
    '高 K 有头先验': ['3/ours_k/ours_k'],
    '高 K 无头先验': ['4/flat_k'],
}
COLS = ['Llama 0', 'Llama 1', 'Qwen 0']


def load(group, idx, manifest, reference):
    folder = RESULTS / (('aime60_round' if group[0].isdigit() else 'freeze/') + group)
    model = 'Qwen-7B' if idx == 2 else 'Llama-8B'
    seed = int(idx == 1)
    expected = dict(model='deepseek-ai/DeepSeek-R1-Distill-'+model, seed=seed, item_seed=seed,
                    method=folder.name, temperature=.6, top_p=.95, max_new_tokens=32768,
                    batch_size=1, sink=32, page_size=128, group_size=32)
    if group.startswith('qwen_sealed/'):
        expected.update(normalize_channels=True, head_prior=True, decode_q=False, t_cal=512)
    if group.startswith('partial/'):
        expected.update(normalize_channels=.5, head_prior=True, decode_q=False, t_cal=512)
    rows = {}
    for path in sorted(folder.glob('*.json')):
        r = json.loads(path.read_text())
        key = r['dataset'], r['id']
        if key in rows or key not in manifest or manifest[key] != r['gold']:
            raise ValueError(f'{path} invalid item or gold')
        for field, value in expected.items():
            if r.get(field) != value:
                raise ValueError(f'{path} {field} mismatch')
        if r['k_bits'] + r['v_bits'] != 4.953125:
            raise ValueError(f'{path} mismatched nominal budget')
        prompt = r['prompt_sha256'], r['prompt_tokens']
        if reference.setdefault((model,key), prompt) != prompt:
            raise ValueError(f'{path} prompt mismatch')
        rows[key] = int(r['correct']), int(r['hit_cap']), int(r['valid_format']), r['new_tokens']
    return rows


def stats(delta):
    boot = np.random.default_rng(42).choice(delta, (10000, len(delta))).mean(1)
    lo, hi = np.percentile(boot, [2.5,97.5])
    return f'{delta.mean()*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}]'


def main():
    manifest = {(r['dataset'],r['id']):r['gold'] for r in
                json.loads((RESULTS/'aime60_round1/manifest.json').read_text())}
    if len(manifest) != 60:
        raise ValueError('Invalid AIME manifest')
    ref = {}
    groups = {name:[load(path,i,manifest,ref) for i,path in enumerate(paths)]
              for name,paths in GROUPS.items()}
    now = datetime.now(ZoneInfo('Asia/Shanghai'))
    lines = ['# AIME 消融对照', '', f'北京时间 {now:%Y-%m-%d %H:%M}。在项目根目录执行 `python -m eval.nonbaseline_audit` 更新。', '',
             '## 实验设置', '',
             '主方法采用全部已封存页的注意力先验。E01 使用远距先验。去归一化和部分归一化基于远距先验，与主方法比较时同时改变了两项设置。', '',
             '所有组按题号、标准答案、模型、种子、提示哈希与长度、采样和预算元数据核对。AIME 2025 和 2026 各 30 题，32K 上限，名义 2.4765625 bit。结果取自逐题记录，不重新判卷。', '',
             '## 自由生成', '', '列名数字表示种子。每格为答对数 / 已完成数，未满 60 不作结论。', '',
             '|方法|Llama 0|Llama 1|Qwen 0|','|---|---:|---:|---:|']
    scores = {}
    for name, runs in groups.items():
        cells = ['—']*3
        for i,run in enumerate(runs):
            cells[i] = f'{sum(x[0] for x in run.values())}/{len(run)}'
            if len(run) == 60:
                scores[name,i] = np.array([run[k][0] for k in sorted(manifest)])
        lines.append('|'+name+'|'+'|'.join(cells)+'|')
    lines.extend(['', '## 完整组配对差值', '',
                  '正值表示全历史先验占优。单位为百分点，括号内为按题重采样 10,000 次的 95% 区间。Llama 双种子先对同题取平均。区间未校正多重比较。', '',
                  '|全历史先验减去|Llama 0|Llama 1|Llama 双种子|Qwen 0|','|---|---:|---:|---:|---:|'])
    for name in list(groups)[1:]:
        diff = {i:scores['全历史先验',i]-scores[name,i] for i in range(3) if (name,i) in scores and ('全历史先验',i) in scores}
        if 0 in diff and 1 in diff:
            diff[3] = (diff[0]+diff[1])/2
        lines.append('|'+name+'|'+'|'.join(stats(diff[i]) if i in diff else '—' for i in [0,1,3,2])+'|')
    lines.extend(['', '## 生成长度与截断', '', '|方法|组|完成|触顶|格式有效|平均生成 token|','|---|---|---:|---:|---:|---:|'])
    for name,runs in groups.items():
        for col,run in zip(COLS,runs):
            if run:
                _,cap,valid,tokens = np.array(list(run.values())).sum(0)
                lines.append(f'|{name}|{col}|{len(run)}|{cap}|{valid}|{tokens/len(run):.0f}|')
    lines.extend(['', '## 解释边界', '',
                  'E00 和 E01 均保留提示 Q，不能据此断言移除全部 Q 会损失多少。E10 和 E11 额外使用解码 Q。高 K 对照同时更改 V 预算。', '',
                  '只有两个完整种子均支持远距先验时才报告方向一致。机制回放、自由生成和系统原型须分别报告。AIME 已参与方法选择，泛化应由冻结后的独立任务验证。'])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(OUT)


if __name__ == '__main__':
    main()
