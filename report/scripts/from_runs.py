"""Read-only LAB checkpoint analysis. No cached metrics or notebook outputs."""
from itertools import combinations
from pathlib import Path
import json

import pandas as pd
import torch

from grokking import analysis as ga
from grokking.engine import Run, check_run, load
from grokking.tasks import modular
from .checkpoints import compact_model, inventory, select
from run_lab import conditions


def plan(root, cfg, sections="12345678", *, partial_lr=False):
    if not root.is_dir():
        raise FileNotFoundError(f"Нет папки с моделями: {root}")
    index = inventory(root)
    if not index:
        raise ValueError(f"{root}: не найдены модели с историей")
    jobs, missing, omitted = [], [], []
    for sec in sections:
        group = cfg[sec]
        for seed in dict.fromkeys(group["seeds"]+group.get("two_layer_seeds", [])):
            for change, extra in conditions(cfg,sec,seed):
                opts = {**cfg["base"], **change}
                rec = select(index,seed,opts,extra,sec)
                desc = f"№{sec} seed={seed} {change} {extra}"
                if rec is None:
                    if sec=="6" and partial_lr and opts["warmup"]!=cfg["base"]["warmup"]:
                        omitted.append(desc)
                    else:
                        missing.append(desc)
                    continue
                path = rec["path"]
                interval = group.get("checkpoint_every",opts["checkpoint_every"])
                steps = list(range(0,opts["steps"],interval))+[opts["steps"]]
                if "fraction" in extra:
                    # Polynomial tables only require final weights and training history.
                    files = []
                else:
                    files = sorted(path.parent.glob("step_*.pt"),key=lambda p:int(p.stem[5:]))
                    actual = [int(p.stem[5:]) for p in files]
                    if actual != steps:
                        missing.append(f"{desc} {path.parent}: ожидалось {len(steps)} снимков, найдено {len(actual)}")
                        continue
                jobs.append((sec,seed,opts,extra,path,files))
    if missing:
        raise ValueError(f"Недоступно условий: {len(missing)}. Обучение не запущено автоматически.\n"+"\n".join(missing))
    return jobs,omitted


def diff(a,b):
    return None if a is None or b is None else a-b


def online(rows,metrics,group):
    d=pd.DataFrame(rows)
    early=d[(d.step>0)&(d.step<group["early_end"])]
    late=d[d.step>=group["late_start"]]
    t=ga.first_step(rows,"online")
    return dict(K=len(metrics["eval_freqs"]),T_R_posthoc=metrics["T_R"],T_R_online=t,
                T_lock=ga.lock_step(d.step,d.overlap),Delta_T_online=diff(metrics["T_test_ckpt"],t),
                early_overlap_mean=early.overlap.mean(),
                **{"early_rel_diff_mean_%":early.rel.mean(),
                   "late_within_5%_frac":(late.rel.abs()<=5).mean()})


def read_run(path,opts,extra,seed,device):
    if not extra:
        run=load(path,device=device)
    else:
        raw=torch.load(path,map_location="cpu",weights_only=True)
        for k in ("lr","weight_decay","every"):
            if k in raw and raw[k]!=opts[k]:
                raise ValueError(f"{path}: несовместимый {k}")
        params=dict(p=opts["p"],operation="asym_poly" if "fraction" in extra else "add",
                    fraction=extra.get("fraction",opts["fraction"]))
        run=Run(dict(task="modular",params=params,random_state=seed),compact_model(path,opts).to(device),
                step=raw["final_step"],history=raw["history"],run_id=raw.get("run_id"))
    if [r["step"] for r in run.history]!=list(range(0,opts["steps"],opts["every"]))+[opts["steps"]]:
        raise ValueError(f"{path}: неполная история или другой интервал измерений")
    return run


@torch.no_grad()
def measure(job,device,needs_online):
    sec,seed,opts,extra,path,files=job
    run=read_run(path,opts,extra,seed,device)
    if "fraction" in extra:
        return ga.lab_metrics(run.history),[]
    result=ga.analyze_run(run,plot=False,all_frequencies=False)
    info=ga.lab_frequencies(result)
    keys=info["eval_freqs"]
    if not extra and opts["activation"]=="relu" and not opts.get("cosine_decay"):
        info.update(ga.wd_spectrum(result))
    else:
        info["clean_freqs"]=sorted(k for k in result["neuron_freqs"].unique().tolist() if k>0)
    energy=ga.freq_energy_map(result["fourier_logits"])
    info["eta_clean"]=sum(energy[k] for k in info["clean_freqs"])
    del result
    basis=ga.basis(opts["p"])
    final={k:v.detach().cpu().clone() for k,v in run.model.state_dict().items()}
    curve=[]
    for f in files:
        raw=torch.load(f,map_location="cpu",weights_only=True)
        if not extra:
            check_run(run,raw.get("run_id"),raw["config"])
        state=raw["state_dict" if extra else "model"]
        step=int(f.stem[5:])
        if raw["step"]!=step or (step==opts["steps"] and
                any(not torch.equal(v,state[k]) for k,v in final.items())):
            raise ValueError(f"Несовместимый снимок {f}")
        run.model.load_state_dict(state)
        run.step=step
        q=ga.analyze_run(run,keys=keys,details=False,plot=False,all_frequencies=False)
        row={k:q[k] for k in ("step","test_loss","trig_loss_test","excluded_loss_2D_full")}
        if needs_online:
            now=(ga.readout_energy(run.model,basis).topk(len(keys)).indices+1).tolist()
            value=ga.analyze_run(run,keys=now,details=False,plot=False,all_frequencies=False)["trig_loss_test"]
            row.update(online=value,overlap=len(set(now)&set(keys))/len(keys),
                       rel=100*(value-row["trig_loss_test"])/max(row["trig_loss_test"],1e-30))
        curve.append(row)
    if needs_online:
        from .protocol import strict_scores
        info.update(strict_scores(run.history,curve))
    info.update(ga.lab_metrics(run.history,curve))
    return info,curve


def write(rows,dest,name):
    pd.DataFrame(rows).to_csv(dest/(name+".csv"),index=False)


def controls(cfg,old):
    p=cfg["base"]["p"]
    ref=torch.load("reference/progress.pt",map_location="cpu",weights_only=True)["rows"]
    write([{k:v for k,v in r.items() if isinstance(v,(float,int))} for r in ref],old,"reference")
    grid,mask=modular(p,"add",42,cfg["base"]["fraction"])
    controls=[]
    for scale,keys in [(20,[12,20,55] if p==113 else [1,2,3]),(30,list(range(1,p//2+1)))]:
        z=torch.nn.functional.one_hot(grid.targets,p).double()*mask[:,None]*scale
        q=ga.projections(z,mask,keys,all_frequencies=False)
        controls.append(dict(scale=scale, K=len(keys), test_acc=q["test_acc"],
                             restricted_acc=q["trig_acc_test"], test_loss=q["test_loss"],
                             restricted_loss=q["trig_loss_test"]))
    write(controls,old,"control")


def analyze(jobs,cfg,dest,device):
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"curves").mkdir(exist_ok=True)
    online_paths={j[4] for j in jobs if j[0]=="2"}
    cache={}
    rows={k:[] for k in "12345678"}
    modes,manifest=[],[]
    for job in jobs:
        sec,seed,o,extra,path,files=job
        p=o["p"]
        print(f"№{sec} · seed {seed} · {path}",flush=True)
        if path not in cache:
            cache[path]=measure(job,device,path in online_paths)
            if cache[path][1]:
                write(cache[path][1],dest/"curves",str(len(cache)))
        m,curve=cache[path]
        manifest.append(dict(section=sec,seed=seed,options=o,extra=extra,path=str(path),
                             checkpoints=len(files),curve=list(cache).index(path)+1 if curve else None))
        r=dict(m,seed=seed)
        if sec=="1":
            r.update({"T_Test(0.1)":m["T_test_ckpt"],"T_R(0.1)":m["T_R"]})
        elif sec=="2":
            r.update(online(curve,m,cfg["2"]))
        elif sec=="3":
            name=o["activation"]
            if o.get("max_grad_norm"):
                name+=f"_clip{o['max_grad_norm']:g}"
            r.update(activation=name,first=m["T_test"],peak=m["max_loss_after_test"],exits=m["N_exits"])
        elif sec=="4" or (sec=="8" and extra):
            depth=o["layers"]
            frac=extra.get("fraction",o["fraction"])
            task="add" if sec=="4" else "asym_poly"
            grid,mask=modular(p,task,seed,frac)
            run=read_run(path,o,extra,seed,device)
            spec=ga.analyze_model(run.model,grid.tokens,grid.targets,mask,layerwise=True)
            lens=spec["lens"]
            r.update(layers=depth,task="add" if sec=="4" else "a^2+ab+b",f_train=frac,
                     L0_test_acc=lens[0]["test_acc"],K_2d_85=lens[-1]["K_2d_85"],
                     K_2d_pairs_85=lens[-1]["K_2d_85"],L0_WL_freqs=spec["wl"][0]["top_freqs"],
                     L1_WL_freqs=spec["wl"][1]["top_freqs"] if depth==2 else [],
                     **{"T_Test(0.1)":m["T_test"],"diag_only_%":lens[-1]["diag_only_pct"]})
            if sec=="8" and depth==1:
                y=grid.targets
                modes.append(dict(seed=seed,fraction=frac,mode_acc=float((y[~mask]==y[mask].mode().values).double().mean())))
        elif sec=="8":
            continue
        elif sec=="5":
            r.update(layers=o["layers"],WD=o["weight_decay"],steps=o["steps"])
        elif sec=="6":
            r.update(warmup_steps=o["warmup"],scheduler="Cosine" if o["cosine_decay"] else "Constant")
        elif sec=="7":
            full=int(p*p*o["fraction"])
            size=extra.get("batch_size",full)
            r.update(batch_size=size,T_test_epochs=m["T_test"]*size/full if m["T_test"] is not None else None)
        rows[sec].append(r)
    for sec,key,base in [("3","activation","relu"),("7","batch_size",int(p*p*cfg["base"]["fraction"]))]:
        ref={r["seed"]:r["T_test"] for r in rows[sec] if r[key]==base}
        for r in rows[sec]:
            t=ref[r["seed"]]
            r["shift_vs_relu_%" if sec=="3" else "steps_vs_fullbatch_%"]=(
                100*(r["T_test"]/t-1) if t and r["T_test"] is not None else None)
    p=cfg["base"]["p"]
    pairs=[]
    for a,b in combinations(rows["1"],2):
        x,y=set(a["clean_freqs"]),set(b["clean_freqs"])
        pairs.append(dict(seed1=a["seed"],seed2=b["seed"],J=len(x&y)/len(x|y) if x|y else None))
    write(pairs,dest,"jaccard")
    for sec,name in zip("1234567",["01_seeds","02_online","03_activation","depth","weight_decay","warmup_partial","07_batch"]):
        if rows[sec]:write(rows[sec],dest,name)
    if rows["3"]:write(rows["3"],dest,"stability")
    if rows["8"]:
        write(modes,dest,"mode")
        write([r for r in rows["8"] if r["layers"]==1],dest,"08_poly")
        write([r for r in rows["8"] if r["layers"]==2],dest,"04_08_depth")
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))
    return rows


def checkpoint_view(rows,old):
    # Alternative view on the checkpoint grid, never silently read historical CSVs.
    write(rows["1"],old,"01_seeds")
    write([{"seed":r["seed"],"T_Test(0.1)":r["T_test_ckpt"],"Delta_T_online":r["Delta_T_online"]}
           for r in rows["2"]],old,"02_online")
    write([dict(r,**{"T_Test(0.1)_steps":r["T_test_ckpt"],"T_R(0.1)_steps":r["T_R"]})
           for r in rows["7"]],old,"07_batch")
