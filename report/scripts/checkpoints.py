"""Locate compatible checkpoints and restore compact models without training."""
import os
from collections import defaultdict
from pathlib import Path

import torch
from grokking.experiments import _check_modular_config
from grokking.model import Transformer

FILES = {"run.pt", "poly_run.pt", "poly_L2_run.pt", "minibatch_run.pt"}


def inventory(root):
    # Keep only metadata in memory, even with many optimizer states on Drive.
    index = defaultdict(list)
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in {"exp6_layernorm","exp8_poly_L2_warmup","html"})
        for filename in sorted(FILES.intersection(files)):
            path = Path(folder)/filename
            try:
                raw = torch.load(path, weights_only=True, map_location="cpu")
                cfg = raw.get("config", {})
                seed = cfg.get("random_state", raw.get("seed"))
                history = raw.get("history", [])
                last = raw.get("step", raw.get("final_step"))
                if not history or last != history[-1]["step"] or seed is None:
                    print("Нет полной истории", path)
                    continue
                meta = {k:raw.get(k) for k in ("batch_size","fraction","warmup","cosine_decay","baseline_id","run_id")}
                index[seed].append(dict(meta, path=path, step=last, cfg=cfg))
                del raw
            except Exception as exc:
                print(f"Пропущен {path} ({exc})")
    return index


def select(index, seed, opts, extra, sec):
    full, compact = [], []
    expected = {k:v for k,v in opts.items() if k not in ("steps","checkpoint_every","every")}
    expected.update(model_type="transformer",custom_data=False,hidden=None,head_dim=None,sine=False)
    for r in index.get(seed,[]):
        if r["step"] != opts["steps"]:
            continue
        if r["path"].name=="run.pt":
            try:
                _check_modular_config(r["path"].parent,r["cfg"],r["step"],seed,opts["steps"],expected)
            except (KeyError,ValueError):
                continue
            full.append(r)
        elif extra:
            file = ("poly_L2_run.pt" if opts["layers"]==2 else "poly_run.pt") if "fraction" in extra else "minibatch_run.pt"
            if r["path"].name==file and all(r.get(k)==extra.get(k) for k in ("fraction","batch_size")):
                if (r["warmup"] or 0)==extra.get("warmup",0) and not r["cosine_decay"]:
                    compact.append(r)
    if extra:
        ids = {x["run_id"] for x in full}
        valid = [x for x in compact if not ids or not x["baseline_id"] or x["baseline_id"] in ids]
        # A compact run is self-contained for history. Its baseline may have moved.
        if not valid and compact:
            print("Не совпадает идентификатор базовой модели",compact[0]["path"])
        return valid[0] if valid else None
    prefer = {"1":"exp1_seeds","2":"exp1_seeds","3":"exp3_activations","4":"exp4_depth",
              "5":"exp5_weight_decay","6":"exp6_warmup"}.get(sec,"exp1_seeds")
    if opts["layers"]==1 and opts["weight_decay"]==1 and opts["activation"]=="relu" and sec in ("3","4"):
        prefer="exp1_seeds"
    return min(full,key=lambda r:(prefer not in r["path"].parts,str(r["path"])),default=None)


def compact_model(file,opts):
    sd=torch.load(file,map_location="cpu",weights_only=True)["final_state_dict"]
    p=opts["p"]
    model=Transformer(p+1,3,p+1,width=opts["width"],heads=opts["heads"],layers=opts["layers"],
                      activation=opts["activation"],norm=opts["norm"])
    model.load_state_dict(sd)
    return model.eval()
