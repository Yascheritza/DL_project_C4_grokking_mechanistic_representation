"""Generate the Russian report from the saved evidence, without model training."""
import argparse
import re
from .summary_tables import summary_tables
import csv
from pathlib import Path
from .archive_results import activation_comparison
import pandas as pd
out=Path("report/output/pdf")
src=Path("report/results/current")


def number(x):
    return "н/д" if pd.isna(x) else str(int(x))


def read_extra(folder,name,keys):
    path=folder/name
    if not path.exists():
        return {}
    data=pd.read_csv(path)
    grid={"seed":[42,100],"layers":[1,2],"WD":[0,.1,.5,1],
          "scheduler":["Constant","Cosine"],"warmup_steps":[10,4000]}
    required=set(keys)|{"final_test_acc","T_test"}
    if "WD" in keys:
        required.add("T_stable")
    if required-set(data):
        raise ValueError(f"{path} lacks {sorted(required-set(data))}")
    for key in keys:
        if not data[key].isin(grid[key]).all():
            raise ValueError(f"Unexpected {key} in {path}")
    if not data.final_test_acc.between(0,1).all():
        raise ValueError(f"Accuracy must be a fraction in {path}")
    for key in required & {"T_test","T_stable"}:
        if not data[key].dropna().isin(range(0,40001,100)).all():
            raise ValueError(f"Unexpected {key} in {path}")
    if "steps" in data and not data.steps.eq(40000).all():
        raise ValueError(f"Expected 40000 steps in {path}")
    if data.duplicated(keys).any():
        raise ValueError(f"Repeated conditions in {path}")
    return {tuple(r[k] for k in keys):r for r in data.to_dict("records")}


def tables(folder, comparison=None, *, src=src, old=Path("report/results/archive"), cfg=None):
    def dataset(name):
        path=src/(name+".csv")
        if not path.exists() and name not in ("08_poly","04_08_depth","mode"):
            path=old/path.name
        return pd.read_csv(path).to_dict("records")

    sizes=[64,256,1024,3830] if cfg is None else [
        *cfg["7"]["batches"],int(cfg["base"]["p"]**2 * cfg["base"]["fraction"])]
    t={}
    t["control"]=[["Балл","K","Test Acc, %","Restricted, %","Test Loss","Restr. Loss"]]
    for r in dataset("control"):
        t["control"].append([r["scale"],r["K"],f'{100*r["test_acc"]:.2f}',f'{100*r["restricted_acc"]:.2f}',
                             f'{r["test_loss"]:.4f}',f'{r["restricted_loss"]:.4f}'])
    t["seeds"]=[["Сид","Частоты","η, %","T","R","ΔT","E","Loss"]]
    for r in dataset("01_seeds"):
        t["seeds"].append([r["seed"],r["clean_freqs"][1:-1],f'{100*r["eta_clean"]:.2f}',
              r["T_Test(0.1)"],r["T_R(0.1)"],r["Delta_T"],("—" if pd.isna(r["Excl_ratio_prereg"]) else f'{r["Excl_ratio_prereg"]:.2e}'),f'{r["final_test_loss"]:.2e}'])
    t["online"]=[["Сид","K","Пересеч., %","Разн., %","Поздн., %","Lock","ΔT online"]]
    for r in dataset("02_online"):
        t["online"].append([r["seed"],r["K"],f'{100*r["early_overlap_mean"]:.1f}',f'{r["early_rel_diff_mean_%"]:+.2f}',
                            f'{100*r["late_within_5%_frac"]:.1f}',r["T_lock"],r["Delta_T_online"]])
    t["activation"]=[["Сид","Функция","T_test","T_R","Выходы","Пик loss","η, %","Test Acc, %"]]
    if comparison is None:
        comparison=activation_comparison(folder)
    for seed in [42,100]:
        if seed in comparison:
            for r in comparison[seed]:
                t["activation"].append([seed,r["activation"],number(r["first"]),number(r.get("T_R")),number(r["exits"]),
                    "н/д" if r["peak"] is None else f'{r["peak"]:.3f}',
                    f'{r["eta_eval"]*100:.2f}',f'{r["final_test_acc"]*100:.2f}'])
        else:
            for r in dataset("stability"):
                if r["seed"]!=seed:
                    continue
                s=next(x for x in dataset("03_activation") if x["seed"]==seed and x["activation"]==r["activation"])
                t["activation"].append([seed,r["activation"],number(r["first"]),number(s["T_R"]),number(r["exits"]),f'{r["peak"]:.3f}',
                                        f'{s["eta_eval"]*100:.2f}',f'{s["final_test_acc"]*100:.2f}'])
    t["batch"]=[["B","T_train","T_test","Эпохи до T_test","Test Acc, %","η, %"]]
    for size in sizes:
        rows=sorted((r for r in dataset("07_batch") if r["batch_size"]==size),key=lambda r:r["seed"])
        t["batch"].append([size]+[" / ".join("—" if pd.isna(r[k]) else f'{r[k]*100:.2f}' if k in ("final_test_acc","eta_eval")
                                  else f'{r[k]:.0f}' for r in rows) for k in
                                 ["T_train","T_test","T_test_epochs","final_test_acc","eta_eval"]])
    t["depth"]=[["Блоки","Сид","T_test","L0 Acc, %","Test Acc, %","Test Loss","K₈₅"]]
    t["poly"]=[["Сид","Блоки","Train, %","Test Acc, %","Мода, %","Test Loss","K₈₅"]]
    for r in dataset("08_poly")+[v for v in dataset("04_08_depth") if v["task"]!="add"]+dataset("depth"):
        if r["task"]=="add":
            t["depth"].append([r["layers"],r["seed"],number(r["T_Test(0.1)"]),f'{r["L0_test_acc"]*100:.2f}',
                               f'{r["final_test_acc"]*100:.2f}',f'{r["final_test_loss"]:.2e}',r["K_2d_85"]])
        if r["task"]!="a^2+ab+b":
            continue
        mode=next(x["mode_acc"] for x in dataset("mode") if x["seed"]==r["seed"] and x["fraction"]==r["f_train"])
        t["poly"].append([r["seed"],r.get("layers",1),round(100*r["f_train"]),f'{100*r["final_test_acc"]:.3f}',
                          f'{100*mode:.3f}',f'{r["final_test_loss"]:.2f}',r.get("K_2d_85",r.get("K_2d_pairs_85"))])
    if cfg is None:
        wd=read_extra(folder if (folder/"weight_decay.csv").exists() else src,"weight_decay.csv",["seed","layers","WD"])
    else:
        wd={(r["seed"],r["layers"],r["WD"]):r for r in dataset("weight_decay")}
    spectral = wd
    if (folder/"wd_spectrum.csv").exists():
        spectral = read_extra(folder,"wd_spectrum.csv",["seed","layers","WD"])
    t["wd_signal"]=[["Сид","L","WD","K чист.","Топ-4, %","Все, %","Фильтр, %","Случ., %","SD, п.п."]]
    for seed in (42,100):
        for depth in (1,2):
            for decay in (0,.1,.5,1):
                rec = spectral.get((seed,depth,decay),{})
                clean = rec.get("clean_freqs")
                if isinstance(clean,str):
                    import ast
                    count = len(ast.literal_eval(clean))
                else:
                    count = number(rec["K_clean"]) if "K_clean" in rec else "—"
                values = [f"{100*rec[k]:.2f}" if k in rec and pd.notna(rec[k]) else "—"
                          for k in ("top4_share","class_full_acc","class_top4_acc","class_random_acc","class_random_sd")]
                t["wd_signal"].append([seed,depth,decay,count,*values])
    lr=read_extra(folder,"warmup_summary.csv",["seed","warmup_steps","scheduler"])
    if not lr:
        lr={(r["seed"],r["warmup_steps"],r["scheduler"]):r for r in dataset("warmup_partial")}
    t["wd"]=[["L","WD","T 42","S 42","A 42, %","T 100","S 100","A 100, %"]]
    t["lr"]=[["Сид","Warmup","T const","T cos","Сдвиг","A const, %","A cos, %"]]
    def val(row,k):
        if row is None or k not in row:
            return "—"
        v=row[k]
        return f"{100*v:.2f}" if k=="final_test_acc" and pd.notna(v) else number(v)
    for l in [1,2]:
        for w in [0,.1,.5,1]:
            t["wd"].append([l,w]+[val(wd.get((s,l,w)),k) for s in (42,100) for k in ("T_test","T_stable","final_test_acc")])
    for s in (42,100):
        for warm in sorted({w for seed,w,_ in lr if seed==s}):
            a,b=[lr.get((s,warm,k)) for k in ("Constant","Cosine")]
            diff=number(b["T_test"]-a["T_test"]) if a and b and "T_test" in a and "T_test" in b else "—"
            t["lr"].append([s,warm,val(a,"T_test"),val(b,"T_test"),diff,val(a,"final_test_acc"),val(b,"final_test_acc")])
    t["lr_detail"]=[["Сид","Warmup","R const","R cos","Loss const","Loss cos"]]
    for seed,warm in sorted({(s,w) for s,w,_ in lr}):
        pair=[lr.get((seed,warm,k),{}) for k in ("Constant","Cosine")]
        t["lr_detail"].append([seed,warm]+[val(r,"T_R") for r in pair]+[
            f'{r["final_test_loss"]:.3g}' if pd.notna(r.get("final_test_loss")) else "—" for r in pair])
    t["milestones"]=[["Сид","Train ≤ 0,001","Test Acc ≥ 95%","Test ≤ 0,1","Устойчивое окно"]]
    for r in dataset("01_seeds"):
        t["milestones"].append([r[k] for k in ("seed","T_train","T_acc95","T_test","T_stable")])
    t["paired"]=[["Сид","Тест по истории","Тест по снимкам","Restricted","ΔT"]]
    for r in dataset("01_seeds"):
        t["paired"].append([r[k] for k in ("seed","T_test","T_Test(0.1)","T_R(0.1)","Delta_T")])
    t["early"]=[["Сид","Финальный набор","Текущий набор","Разница","Фиксация"]]
    for r in dataset("02_online"):
        a,b=r["T_R_posthoc"],r["T_R_online"]
        t["early"].append([r["seed"],a,b,b-a,r["T_lock"]])
    t["decay_effect"]=[["WD","Слоёв","T 42","T 100","Точность 42 / 100, %","Топ-4 42 / 100, %"]]
    for w in [0,.1,.5,1]:
        for l in [1,2]:
            runs=[wd.get((s,l,w),{}) for s in (42,100)]
            pairs=[" / ".join(f"{r[k]*100:.2f}" if k in r and pd.notna(r[k]) else "—" for r in runs)
                   for k in ("final_test_acc","top4_share")]
            t["decay_effect"].append([w,l]+[number(r["T_test"]) if r else "—" for r in runs]+pairs)
    historical=pd.read_csv(old/"01_seeds.csv").merge(pd.read_csv(old/"02_online.csv"),
        on=["seed","T_Test(0.1)"],validate="one_to_one")
    t["archive_seeds"]=[["Сид","Частоты","T","R","ΔT","ΔT online","E"]]
    for r in historical.to_dict("records"):
        t["archive_seeds"].append([r["seed"],r["clean_freqs"],r["T_Test(0.1)"],r["T_R(0.1)"],
            r["Delta_T"],r["Delta_T_online"],f'{r["Excl_ratio_prereg"]:.2e}'])
    t["archive_batch"]=[["B","T 42","T 100","R 42","R 100","Acc 42, %","Acc 100, %"]]
    for size,group in pd.read_csv(old/"07_batch.csv").groupby("batch_size"):
        g=group.sort_values("seed")
        t["archive_batch"].append([size]+[number(x) for k in ("T_Test(0.1)_steps","T_R(0.1)_steps")
            for x in g[k]]+[f"{x*100:.2f}" for x in g.final_test_acc])
    t.update(summary_tables(lr, current=src, archive=old, cfg=cfg))
    return t


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--extra",type=Path,default=Path("report/results/incoming"))
    build(parser.parse_args().extra)


def build(extra=Path("report/results/incoming"), *, tables_only=False):
    doc=Path("report/report.md").read_text()
    comparison=activation_comparison(extra)
    assert not any(line.startswith("!") for line in doc.splitlines()), "Report uses tables only"
    generated=tables(extra,comparison)
    render(doc, generated, src, out, Path("report/C4_filled.md"), tables_only)


def render(doc, generated, src, out, markdown, tables_only):
    names=re.findall(r"^{{(\w+)}}$",doc,re.M)
    if len(names)!=len(generated) or set(names)!=set(generated) or re.search(r"^\s*\|",doc,re.M):
        raise ValueError("Each report table must have exactly one CSV and one placeholder")
    for key in names:
        rows=generated[key]
        with (src/f"table_{key}.csv").open("w",newline="") as f:
            csv.writer(f).writerows(rows)
        doc=doc.replace("{{"+key+"}}","\n".join("| "+" | ".join(map(str,row))+" |" for row in rows))
    assert "{{" not in doc
    if tables_only:
        return
    from .pdf_layout import Canvas, A4, page
    out.mkdir(exist_ok=True,parents=True)
    md=[]
    for line in doc.splitlines():
        if line.startswith("|") and (not md or not md[-1].startswith("|")):
            md.extend([line,"|"+" --- |"*(line.count("|")-1)])
        elif line.startswith("@"):
            md.append("**"+line[1:]+"**")
        elif line.startswith("~ "):
            md.append("*"+line[2:]+"*")
        else:
            md.append(line)
    markdown.write_text("\n".join(md)+"\n")
    pages=doc.split("\n---\n")
    assert len(pages)==14
    c=Canvas(str(out/"C4_report.pdf"),pagesize=A4)
    c.setAuthor("Команда C4")
    c.setTitle("Гроккинг на модульном сложении • Воспроизведение Nanda et al.")
    for i,block in enumerate(pages,1):
        for scale in [1.06,1.03,1,.97,.94,.91,.88,.85,.82]:
            if page(None,block,i,scale)>=52:break
        else:raise ValueError(f"Overflow on page {i}")
        print(i,scale,round(page(c,block,i,scale)))
        c.showPage()
    c.save()


if __name__=="__main__":
    main()
