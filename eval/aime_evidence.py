"""Read-only round 4 analysis. Rows are questions; keep seeds paired within question."""
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/aime60_round4")


def load(folder):
    records = [json.loads(p.read_text()) for p in Path("results/aime60_"+folder).glob("*.json")]
    rows = {(r["dataset"],r["id"]):r for r in records}
    assert len(rows)==len(records)
    return rows


def compare(title, folders, weights):
    rows = [load(f) for f in folders]
    keys = sorted(set.intersection(*(set(r) for r in rows)))
    print(title,len(keys),"/ 60")
    if not keys:
        return
    for i in keys:
        for k in ("gold","prompt_sha256","temperature","top_p","batch_size","max_new_tokens","model"):
            assert len({r[i][k] for r in rows})==1
        for f,r in zip(folders,rows):
            assert r[i]["item_seed"]==int(f.endswith("_seed1"))
    for metric in ("correct","correct16"):
        a = np.array([[r[i][metric] for r in rows] for i in keys],float)
        x = a @ weights * 100
        print(metric, a.sum(0), "gap pp",round(x.mean(),3))
        if len(keys)==60:
            idx = np.random.default_rng(42).integers(60,size=(10000,60))
            print("paired bootstrap 95%",np.percentile(x[idx].mean(1),[2.5,97.5]))


if __name__=="__main__":
    e, f, k = "round2/e01_248","round2/e00_248","round3/ours_k/ours_k"
    compare("Head identity",[e,"round4/perm_e01"],[1,-1])
    compare("Head effect at low K minus high K",[e,f,k,"round4/flat_k"],[1,-1,-1,1])
    check = ["round4/e01_seed1","round4/mix_seed1"]
    compare("Replication",check,[1,-1])
    compare("Two-seed average",[e,"round1/mix248",*check],[.5,-.5,.5,-.5])
    for file in ("routing","controls","ranking","replicate"):
        path = ROOT/(file+".json")
        if not path.exists():
            continue
        audit = json.loads(path.read_text())["traces"]
        print(file, "KL traces",len(audit))
        arrays = {m:np.array([r[m] for r in audit.values()]) for m in next(iter(audit.values()))}
        for name,a in arrays.items():
            ref = arrays["mass_highK" if name.endswith("highK") else "mass"]
            print(name, a.mean(0), "mass reduction %", 100*(1-ref.mean(0)/a.mean(0)),
                  "mass wins", (ref<a).sum(0))
