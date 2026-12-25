"""Rebuild historical tables without running notebook code or training."""
import ast
import base64
import html
import json
import re
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from grokking.tasks import modular
from grokking.analysis import projections, first_step

OUT = Path("report/results/archive")



def saved_table(cells, i):
    raw = "".join(cells[i]["outputs"][0]["data"]["text/html"])
    rows = [[html.unescape(v).strip() for v in re.findall(r"<t[dh]>(.*?)</t[dh]>", line, re.S)][1:]
            for line in re.findall(r"<tr[^>]*>(.*?)</tr>", raw, re.S)]
    assert all(len(row) == len(rows[0]) for row in rows)
    return pd.DataFrame(rows[1:], columns=rows[0])


def array(values):
    if isinstance(values, dict):
        return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"])
    return np.asarray(values)


def activation_comparison(folder):
    """Import each new seed as a complete paired comparison."""
    path = Path(folder)/"exp3_curves.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    if frame.empty or not frame.seed.isin([42,100]).all() or not frame.p.eq(113).all():
        raise ValueError(f"{path}: expected p=113, seeds 42 and/or 100")
    limit = json.loads(Path("configs/lab.json").read_text())["3"]["square_max_grad_norm"]
    clipped = f"square_clip{limit:g}"
    names = ["relu","gelu","square",clipped]
    result = {}
    for seed, group in frame.groupby("seed"):
        if set(group.activation)!=set(names):
            raise ValueError(f"{path}: seed {seed} requires {names}")
        rows = []
        for name in names:
            d = group[group.activation==name].sort_values("step")
            norms = d.max_grad_norm
            bound_ok = norms.eq(limit).all() if name==clipped else norms.isna().all()
            if not bound_ok or d.step.tolist()!=list(range(0,40001,250)):
                raise ValueError(f"{path}: invalid clipping or checkpoint grid for {seed}, {name}")
            for field in ("eta_eval","final_test_acc"):
                if not d[field].between(0,1.000001).all() or d[field].nunique()!=1:
                    raise ValueError(f"{path}: invalid {field}")
            x, y = d.step.to_numpy(), d.test_loss.to_numpy()
            if not np.isfinite(y).all() or (y<0).any():
                raise ValueError(f"{path}: invalid test loss")
            hits = np.flatnonzero(y<=.1)
            first = int(x[hits[0]]) if hits.size else None
            peak = float(y[hits[0]:].max()) if hits.size else None
            exits = int(((y[:-1]<=.1)&(y[1:]>.1)).sum()) if hits.size else None
            rows.append(dict(seed=int(seed), activation=name, first=first, peak=peak, exits=exits,
                             eta_eval=float(d.eta_eval.iloc[0]), final_test_acc=float(d.final_test_acc.iloc[0])))
        result[int(seed)] = rows
    return result


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    cells = json.loads(Path("report/sources/archive_outputs.json").read_text())["cells"]
    for i, name in [(3,"01_seeds"), (7,"02_online"), (10,"03_activation"),
                    (13,"07_batch"), (16,"08_poly"), (19,"04_08_depth")]:
        saved_table(cells,str(i)).to_csv(OUT / f"{name}.csv",index=False)
    base = pd.read_csv(OUT / "01_seeds.csv")
    sets = [set(ast.literal_eval(x)) for x in base.clean_freqs]
    pairs = []
    for i,j in combinations(range(len(sets)),2):
        a,b = sets[i],sets[j]
        m,n = len(a),len(b)
        expected = sum(k/(m+n-k)*comb(m,k)*comb(56-m,n-k)/comb(56,n) for k in range(min(m,n)+1))
        pairs.append([base.seed[i],base.seed[j],len(a&b)/len(a|b),expected])
    pd.DataFrame(pairs,columns=["seed1","seed2","J","E_J_uniform"]).to_csv(OUT/"jaccard.csv",index=False)
    ref=torch.load("reference/progress.pt",map_location="cpu",weights_only=True)["rows"]
    pd.DataFrame([{k:v for k,v in r.items() if isinstance(v,(float,int))} for r in ref]).to_csv(OUT/"reference.csv",index=False)
    poly=[]
    for seed in [42,100]:
        for frac in [.3,.6,.8]:
            grid,mask=modular(113,"asym_poly",seed,frac)
            y=grid.targets
            mode=int(y[mask].mode().values)
            poly.append([seed,frac,mode,int((~mask).sum()),float((y[~mask]==mode).double().mean())])
    pd.DataFrame(poly,columns=["seed","fraction","mode","n_test","mode_acc"]).to_csv(OUT/"mode.csv",index=False)
    grid,mask=modular(113,"add",42,.3)
    controls=[]
    for scale,keys in [(20,[12,20,55]),(30,list(range(1,57)))]:
        z=torch.nn.functional.one_hot(grid.targets,113).double()*mask[:,None]*scale
        q=projections(z,mask,keys,all_frequencies=False)
        controls.append([scale,len(keys),q["test_acc"],q["trig_acc_test"],q["test_loss"],q["trig_loss_test"]])
    pd.DataFrame(controls,columns=["scale","K","test_acc","restricted_acc","test_loss","restricted_loss"]).to_csv(OUT/"control.csv", index=False)
    times=[]
    for i in [2,9,12,15,18]:
        for line in cells[str(i)]["outputs"][0]["text"]:
            for setup,minutes in re.findall(r"^(.+?)\(trained in ([\d.]+) min\)",line,re.M):
                times.append([i,setup.strip(),float(minutes)])
    pd.DataFrame(times,columns=["cell_index","setup","minutes"]).to_csv(OUT/"timing.csv",index=False)
    print("Source timings, minutes",len(times),sum(x[-1] for x in times))
    for k in ["test_loss","trig_loss_test","train_loss"]:
        print(k,first_step(ref,k,.1),first_step(ref,k,1e-5))
    print(base[["T_Test(0.1)","Delta_T","eta_clean"]].agg(["mean","std","min","max"]))


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
