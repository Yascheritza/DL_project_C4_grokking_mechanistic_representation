"""Numerical checks behind the discussion and the preregistration scorecard."""
import json
from .archive_results import activation_comparison
from pathlib import Path
import numpy as np
import pandas as pd
from grokking.engine import linear_warmup_lr

src=Path("report/results/current")
old=Path("report/results/archive")


def audit():
    base=pd.read_csv(src/"01_seeds.csv")
    assert set(base.seed)=={42,100,777,2023,999}
    assert (base["T_Test(0.1)"]-base["T_R(0.1)"]==base.Delta_T).all()
    ref=pd.read_csv(old/"reference.csv").set_index("step")
    window=ref.loc[2000:8000]
    pairs=pd.read_csv(src/"jaccard.csv")
    online=pd.read_csv(src/"02_online.csv")
    acts=pd.read_csv(src/"03_activation.csv")
    batch=pd.read_csv(src/"07_batch.csv")
    t=base["T_Test(0.1)"]
    dt=base.Delta_T
    ref_t=int(ref.index[ref.test_loss<=.1][0])
    ref_r=int(ref.index[ref.trig_loss_test<=.1][0])
    wd=pd.read_csv(src/"weight_decay.csv")
    assert len(wd)==16 and not wd.duplicated(["seed","layers","WD"]).any()
    assert wd.T_test.notna().equals(wd.WD>=.5)
    assert wd[wd.WD==0].K_clean.eq(0).all()
    stats=dict(history_mean=base.T_test.mean(),history_sd=base.T_test.std(),
               wd_reached=wd.groupby("WD").T_test.count().to_dict(),
               excl_available=base.Excl_ratio_prereg.count(),test_mean=t.mean(),test_sd=t.std(),max_relative_deviation=(base.T_test/base.T_test.mean()-1).abs().max(),
               gap_mean=dt.mean(),gap_sd=dt.std(),seeds_in_window=t.between(9000,12000).sum(),
               gap_ge_1500=(dt>=1500).sum(),gap_ge_2000=(dt>=2000).sum(),
               eta_mean=base.eta_clean.mean(),eta_sd=base.eta_clean.std(),
               clean_k_4_to_6_and_eta85=(base.K_clean.between(4,6)&(base.eta_clean>=.85)).sum(),
               J=pairs.J.mean(),J_max=pairs.J.max(),J_null=pairs.E_J_uniform.mean(),
               excl_ge_1e4=(base.Excl_ratio_prereg>=1e4).sum(),reference_T_test=ref_t,
               reference_T_R=ref_r,reference_Delta_T=ref_t-ref_r,
               reference_dominance=(window.trig_loss_test<window.test_loss).all(),
               ratio_at_8000=ref.loc[8000,"test_loss"]/ref.loc[8000,"trig_loss_test"],
               ratio_at_9500=ref.loc[9500,"test_loss"]/ref.loc[9500,"trig_loss_test"],
               reference_excl_ratio=ref.loc[2000:12000].excluded_loss_2D_full.max()/
                                    ref.loc[500:2000].excluded_loss_2D_full.min(),
               reference_decreases=(ref.loc[2000:12000].excluded_loss_2D_full.diff()<0).sum(),
               online_late_all_5pct=(online["late_within_5%_frac"]==1).sum(),
               gelu_within_15=(acts.query("activation=='gelu'")["shift_vs_relu_%"].abs()<=15).sum(),
               square_under_5500=(acts.query("activation=='square'")["T_test"]<5500).sum(),
               batch_256_in_range=batch.query("batch_size==256")["steps_vs_fullbatch_%"].between(-35,-20).sum(),
               recorded_minutes=pd.read_csv(old/"timing.csv").minutes.sum())
    cfg=json.loads(Path("configs/lab.json").read_text())
    steps=cfg["base"]["steps"]
    stats["lr_warmup_steps"]=round(steps*cfg["6"]["warmup_fraction"][0])
    for name,horizon in [("constant",None),("cosine",steps)]:
        stats["lr_sum_"+name]=sum(linear_warmup_lr(cfg["base"]["lr"],i,stats["lr_warmup_steps"],cosine_steps=horizon,min_lr=cfg["6"]["min_lr"])
                                  for i in range(1,steps+1))
    stats={k:v.item() if isinstance(v,np.generic) else v for k,v in stats.items()}
    stats["activation_current"]=activation_comparison(Path("report/results/incoming")) or (
        pd.read_csv(src/"stability.csv").to_dict("records"))
    assert wd.class_top4_acc.between(0,1).all()
    stats["wd_filter_accuracy"]=wd.groupby("WD").class_top4_acc.agg(["min","max"]).to_dict("index")
    text=json.dumps(stats,indent=2)
    (src/"audit.json").write_text(text+"\n")
    print(text)


if __name__=="__main__":
    audit()
