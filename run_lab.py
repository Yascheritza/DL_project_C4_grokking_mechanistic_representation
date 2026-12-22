"""Standalone CLI for new runs. Archived results live separately in report/results/archive."""
import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd
import torch

import grokking as g
from grokking.analysis import (analyze_model, cached_trajectory, first_step, lab_frequencies,
                               lab_metrics, lock_step, readout_energy, wd_spectrum)
from grokking.experiments import activation_curve, reuse_modular_run, train_from_baseline


def conditions(cfg, section, seed):
    group = cfg[section]
    if section in ("1","2"):
        yield {}, {}
    if section=="3":
        for act in group["activations"]:
            yield {"activation":act}, {}
            if act=="square" and group.get("square_max_grad_norm") is not None:
                yield {"activation":act,"max_grad_norm":group["square_max_grad_norm"]}, {}
    if section=="4":
        for depth in group["depths"]:
            yield {"layers":depth}, {}
    if section=="5":
        for depth in group["depths"]:
            for wd in group["decay"]:
                yield {"layers":depth,"weight_decay":wd}, {}
    if section=="6":
        base=cfg["base"]
        for warm in [base["warmup"]]+[round(base["steps"]*v) for v in group["warmup_fraction"]]:
            for schedule in group["schedules"]:
                yield {"warmup":warm,"cosine_decay":schedule=="cosine","min_lr":group["min_lr"]}, {}
    if section=="7":
        yield {}, {}
        for size in group["batches"]:
            yield {}, {"batch_size":size,"warmup":group["warmup"]}
    if section=="8":
        for depth in [1,2]:
            if seed not in group["two_layer_seeds" if depth==2 else "seeds"]:
                continue
            yield {"layers":depth}, {}
            for frac in group["two_layer_fractions" if depth==2 else "fractions"]:
                yield {"layers":depth}, {"fraction":frac,"warmup":group["warmup"]}


def online(folder, curve, keys, device, p, group):
    rows=[]
    for ref, path in zip(curve,sorted(folder.glob("step_*.pt")),strict=True):
        snap=g.load(path,device=device)
        assert snap.step==ref["step"]
        current=(readout_energy(snap.model,g.basis(p)).topk(len(keys)).indices+1).tolist()
        q=g.analyze_run(snap,keys=current,details=False,plot=False,all_frequencies=False)
        rows.append(dict(step=snap.step,overlap=len(set(current)&set(keys))/len(keys),
                         rel_pct=100*(q["trig_loss_test"]-ref["trig_loss_test"])/max(ref["trig_loss_test"],1e-30),
                         loss=q["trig_loss_test"],keys=current))
    d=pd.DataFrame(rows)
    d.to_csv(folder/"online.csv",index=False)
    early=d[(d.step>0)&(d.step<group["early_end"])]
    late=d[d.step>=group["late_start"]]
    return dict(T_R_online=first_step(rows,"loss"),T_lock=lock_step(d.step,d.overlap),
                early_overlap=early.overlap.mean(),early_rel_pct=early.rel_pct.mean(),
                late_within_5=(late.rel_pct.abs()<=5).mean())


def smoke_config(cfg):
    from copy import deepcopy
    cfg=deepcopy(cfg)
    cfg["base"].update(p=11,width=16,steps=20,every=2,checkpoint_every=5)
    cfg["7"]["batches"]=[4,8,16]
    cfg["8"]["checkpoint_every"]=5
    return cfg


def compatible_config(saved, cfg):
    """Allow reusing a larger warmup grid if all other settings match."""
    if saved == cfg:
        return True
    if "6" not in saved or "6" not in cfg:
        return False
    wanted = cfg["6"]["warmup_fraction"]
    return (set(wanted).issubset(saved["6"].get("warmup_fraction", []))
            and {**saved, "6": {**saved["6"], "warmup_fraction": wanted}} == cfg)


def run(cfg, root, sections, device, *, train_only=False):
    root.mkdir(exist_ok=True,parents=True)
    spec=root/"config.json"
    if spec.exists():
        previous=json.loads(spec.read_text())
        # Adding a separately named condition leaves original checkpoints compatible.
        if "3" in previous and "3" in cfg and "square_max_grad_norm" not in previous["3"] and "square_max_grad_norm" in cfg["3"]:
            previous["3"]["square_max_grad_norm"]=cfg["3"]["square_max_grad_norm"]
        if not compatible_config(previous,cfg):
            raise ValueError("Choose a fresh --root for a different configuration")
    spec.write_text(json.dumps(previous if spec.exists() else cfg,indent=2))
    gpu=torch.cuda.get_device_name() if device.startswith("cuda") else device
    (root/"environment.json").write_text(json.dumps(dict(python=platform.python_version(),
        torch=str(torch.__version__),device=gpu,cuda=torch.version.cuda),indent=2))
    base=cfg["base"]
    for sec in sections:
        results=[]
        curves=[]
        group=cfg[sec]
        for seed in dict.fromkeys(group["seeds"]+group.get("two_layer_seeds",[])):
            for change,extra in conditions(cfg,sec,seed):
                start=time.monotonic()
                opts={**base,**change}
                name="L{layers}_{activation}_wd{weight_decay:g}_w{warmup}".format(**opts)
                if opts.get("max_grad_norm") is not None:
                    name+=f"_clip{opts['max_grad_norm']:g}"
                if opts.get("cosine_decay"):
                    name+="_cos"
                path=root/f"seed_{seed}"/name
                model,source,status=reuse_modular_run(root,path,random_state=seed,device=device,
                                                       track_grad_norm=True,**opts)
                poly="fraction" in extra
                data=None
                if extra:
                    path=source/("poly_"+str(extra["fraction"]) if poly else "B"+str(extra["batch_size"]))
                    model,data,status=train_from_baseline(source,path,device=device,steps=base["steps"],
                        every=base["every"],checkpoint_every=group.get("checkpoint_every",base["checkpoint_every"]),
                        **extra)
                else:
                    path=source
                if train_only:
                    continue
                pd.DataFrame(model.history).to_csv(path/"history.csv",index=False)
                row=dict(seed=seed,steps=base["steps"],layers=opts["layers"],WD=opts["weight_decay"],activation=opts["activation"],
                         warmup_steps=extra.get("warmup",opts["warmup"]),
                         scheduler="Cosine" if opts.get("cosine_decay") else "Constant",
                         fraction=extra.get("fraction",base["fraction"]),batch_size=extra.get("batch_size","full"),
                         task="asym_poly" if poly else "add",status=status,folder=str(path))
                if sec=="3":
                    row["max_grad_norm"]=opts.get("max_grad_norm")
                if not poly:
                    analysis=g.analyze_run(model,plot=False,all_frequencies=False)
                    info=lab_frequencies(analysis)
                    if sec=="5":
                        row.update(wd_spectrum(analysis))
                    del analysis
                    curve=cached_trajectory(path,path/"trajectory.pt",info["eval_freqs"],device,
                                            baseline=source if extra else None)
                    row.update(info,**lab_metrics(model.history,curve))
                    if sec=="2":
                        row.update(online(path,curve,info["eval_freqs"],device,base["p"],group))
                    if sec=="3":
                        curves.extend(activation_curve(model,curve,info["eta_eval"]))
                    if sec in ("3","5"):
                        row["max_grad_sampled"]=max((r["grad_norm"] for r in model.history if r.get("grad_norm") is not None),default=None)
                else:
                    row.update(lab_metrics(model.history))
                if sec in ("4","8"):
                    if data is None:
                        grid,mask=g.tasks.modular(base["p"],"add",seed,base["fraction"])
                        data=(grid.tokens,grid.targets,mask)
                    layer=analyze_model(model.model,*data,layerwise=True)
                    row.update(K_2d_85=layer["lens"][-1]["K_2d_85"],L0_acc=layer["lens"][0]["test_acc"])
                row["elapsed_s"]=time.monotonic()-start
                results.append(row)
                pd.DataFrame(results).to_csv(root/f"exp{sec}.csv",index=False)
                print(sec,seed,path,status,flush=True)
        if sec=="3" and not train_only:
            pd.DataFrame(curves).to_csv(root/"exp3_curves.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/lab.json")
    parser.add_argument("--sections",nargs="+",choices=list("12345678"),required=True)
    parser.add_argument("--root",type=Path)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    if args.smoke:
        torch.set_num_threads(1)
        cfg=smoke_config(cfg)
    run(cfg,args.root or Path("runs/smoke" if args.smoke else "runs/reproduction"),args.sections,args.device)
