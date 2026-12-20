"""Only report complete measurements with the calibrated K policy."""
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

root = Path('results/freeze/kernel')

def report():
    lines = ['# 校准一致性与实打包性能', '',
             datetime.now(ZoneInfo('Asia/Shanghai')).strftime('北京时间 %F %R'), '',
             'Llama-8B，batch 1，预热 CUDA Graph。固定输入由 AIME 输出重复拼接，贪心解码 2048 步，5 次中位数。预填充和解码均计入请求吞吐，未计模型加载和图捕获。BF16 取两档分块中请求吞吐中位数较高者。', '',
             'E01 使用提示 Q、长距离先验、头内归一化。每页立即压缩 V，K 在页对齐的 512 步校准后统一压缩。缓存列统计刷新后驻留容量，临时 K 与统计量另计。峰值为 PyTorch 已分配显存峰值。', '',
             '这是定长系统测试。准确率来自独立的随机采样回放，逐层数值容差通过不能证明自由生成逐 token 相同。', '',
             '|输入 token|方法|预填充 ms|解码 token/s|请求 token/s|缓存 MiB|临时校准 MiB|峰值 MiB|',
             '|---:|---|---:|---:|---:|---:|---:|---:|']
    notes=[]
    for length in (8192,16384,32768):
        p=root/f'calibrated_{length}.json'
        if not p.exists():
            notes.append(f'{length//1024}K 待测')
            continue
        x=json.loads(p.read_text())
        assert x['layers']==32 and x['decode_steps']==2048 and x['alpha']==1 and x['chunk']==4
        assert x['calibration']['refresh']=='tcal_refresh_512'
        rows={r['mode']:r for r in x['rows'] if r['context']==length+32 and len(r['samples'])==5}
        if not {'bf16','bf16_128','refresh'} <= rows.keys():
            notes.append(f'{length//1024}K 未完成')
            continue
        base=max(['bf16','bf16_128'],key=lambda k:rows[k]['medians']['request_tps'])
        for key in (base,'refresh'):
            m=rows[key]['medians']
            vals=[m[k] for k in ('prefill_ms','decode_tps','request_tps','cache_mib','staging_mib','peak_mib')]
            lines.append(f'|{length+32}|{key}|'+''.join(f'{v:.3f}|' for v in vals))
        b,a=rows[base],rows['refresh']
        wins=sum(i['request_tps']>j['request_tps'] for i,j in zip(a['samples'],b['samples']))
        pct=100*(a['medians']['request_tps']/b['medians']['request_tps']-1)
        notes.append(f'{length//1024}K 请求吞吐差 {pct:+.2f}%，按重复序号比较胜出 {wins}/5。')
    if not (root/'verified').exists():
        notes.append('独占复测尚未通过全部检查。')
    out=Path('paper/内核冻结.md')
    tmp=out.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines+['']+notes)+'\n')
    tmp.replace(out)

if __name__=='__main__':
    report()
