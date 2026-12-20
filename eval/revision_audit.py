"""Observable numeric commitments only. No inference about unmarked reasoning."""
from pathlib import Path
import re
from collections import Counter
from eval.aime_evidence import load
from eval.aime_round1 import save

def main():
    out={}
    for f in ['round2/e01_248','round4/e01_seed1','round1/mix248','round4/mix_seed1','round1/bf16']:
        rows={}
        for k,r in load(f).items():
            think,sep,final=r['completion'].partition('</think>')
            matches=re.findall(r'\\boxed\s*\{\s*(\d+)\s*\}',think)
            y=str(r['prediction'])
            tag='unpaired'
            if sep and matches and r['valid_format'] and y.isdigit() and re.search(r'\\boxed\s*\{\s*\d+\s*\}',final):
                a=int(matches[0])
                tag='same' if a==int(y) else 'fix' if r['correct'] else 'break' if a==int(r['gold']) else 'other'
            rows['/'.join(k)]={'first':matches[0] if matches else None,'final':y,'tag':tag}
        print(f,Counter(x['tag'] for x in rows.values()))
        out[f]=rows
    save(Path('results/revision_audit.json'),out)
if __name__=='__main__': main()
