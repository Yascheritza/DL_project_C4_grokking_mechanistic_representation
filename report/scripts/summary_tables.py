"""Generate the configuration, paper comparison and preregistration tables."""
import json
from pathlib import Path

import pandas as pd
import torch


def fmt(x, digits=0):
    if pd.isna(x):
        return "н/д"
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")


def join(values, sep=", "):
    return sep.join(map(str, values))


def configurations(cfg, schedules):
    b = cfg["base"]
    total = b["p"] ** 2
    train = int(total * b["fraction"])
    width, heads = b["width"], b["heads"]
    names = {"relu": "ReLU", "gelu": "GELU", "square": "квадрат"}
    norm = "с LayerNorm" if b["norm"] else "без LayerNorm"
    base = [
        ["Параметр", "Основная серия"],
        ["Данные", f"{fmt(total)} пар, {fmt(train)} train и {fmt(total-train)} test"],
        ["Сеть", f"{b['layers']} блок, ширина {width}, {heads} головы по {width//heads}, MLP {4*width}, {names[b['activation']]}"],
        ["Архитектура", f"Обучаемые позиции, residual, {norm}"],
        ["Оптимизация", f"AdamW, LR {fmt(b['lr'],3)}, WD {b['weight_decay']:g}, полный батч, {fmt(b['steps'])} обновлений"],
        ["Сиды", join(cfg["1"]["seeds"])+". Один сид задаёт и веса, и разбиение"],
        ["Регистрация", f"История через {b['every']} шагов, снимки через {b['checkpoint_every']}, полином через {fmt(cfg['8']['checkpoint_every'])}"],
    ]
    seeds = {i: join(cfg[str(i)]["seeds"]) for i in range(1,9)}
    planned = [b["warmup"]] + [round(f*b["steps"]) for f in cfg["6"]["warmup_fraction"]]
    present = {w for _,w,_ in schedules}
    missing = [fmt(w) for w in planned if w not in present]
    schedule = join([fmt(w) for w in planned if w in present],", " if len(present)>2 else " и ")+" шагов, "+join(cfg["6"]["schedules"]," / ")
    if any((seed,w,sch.capitalize()) not in schedules for seed in cfg["6"]["seeds"]
           for w in present for sch in cfg["6"]["schedules"]):
        schedule += ". Неполные пары"
    if missing:
        schedule += ". " + join(missing," и ") + " без данных"
    poly = cfg["8"]
    def percents(values):
        return join([fmt(f*100) for f in values],"/")+"%"
    clip = cfg["3"]["square_max_grad_norm"]
    plan = [
        ["№","Сиды","Изменение относительно базы"],
        [1,seeds[1],f"{b['layers']} блок, {b['fraction']:.0%}, {names[b['activation']]}, WD {b['weight_decay']:g}, разогрев {b['warmup']}"],
        [2,seeds[2],"K финала, текущий спектр, без обновления модели"],
        [3,seeds[3],join(names[k] for k in cfg["3"]["activations"])+(f" без ограничения и с порогом {clip:g}" if clip else "")],
        [4,seeds[4],"L = "+join(cfg["4"]["depths"]," и ")+", прямое считывание"],
        [5,seeds[5],"L = "+join(cfg["5"]["depths"]," и ")+", WD = "+join([str(w).replace(".",",") for w in cfg["5"]["decay"]]," / ")],
        [6,seeds[6],schedule],
        [7,seeds[7],"B = "+join([fmt(x) for x in cfg["7"]["batches"]]," / ")+f", разогрев {cfg['7']['warmup']}, плюс база"],
        [8,seeds[8]+" / "+join(poly["two_layer_seeds"]),f"1 блок {percents(poly['fractions'])}, 2 блока {percents(poly['two_layer_fractions'])}, разогрев {poly['warmup']}"],
    ]
    return base, plan


def summary_tables(schedules, *, current, archive, cfg=None):
    use_runs = cfg is not None
    cfg = cfg or json.loads(Path("configs/lab.json").read_text())
    def read(name):
        return pd.read_csv(current / (name+".csv"))
    seeds = read("01_seeds")
    ref = pd.read_csv(archive/"reference.csv")
    keys = torch.load("reference/progress.pt", weights_only=True, map_location="cpu")["reference"]["key_freqs"]
    t = seeds["T_Test(0.1)"]
    gap = t-seeds["T_R(0.1)"]
    rt = ref.loc[ref.test_loss<=.1,"step"].iloc[0]
    rr = ref.loc[ref.trig_loss_test<=.1,"step"].iloc[0]
    n = len(seeds)
    def spread(values):
        return f"{fmt(values.mean())} ± {fmt(values.std(ddof=1))}"
    # Column two is a transcription of the paper, not a statistic of our runs.
    comparison = [
        ["Проверка","Статья [1]","Архив [2]","Наши запуски [3]"],
        ["Ключевые частоты","5, ещё 3–4",join(keys),f"{seeds.K_clean.min()}–{seeds.K_clean.max()} на сид"],
        ["Первый T_test","Переход на кривой",fmt(rt),spread(t)],
        ["T_test − T_R","Restricted раньше",fmt(rt-rr),spread(gap)],
        ["Точность в конце","Почти полная",f"{ref.test_acc.iloc[-1]:.2%}",f"100% у {seeds.final_test_acc.eq(1).sum()} из {n}"],
        ["Сетка измерений","См. рис. 7",f"{int(ref.step.diff().median())} шагов",f"{seeds.checkpoint_every.unique().item()} шагов"],
    ]
    depth = [["Сид "+str(read("depth").seed.unique().item()),"Частоты первого блока","Частоты второго блока","Энергия диагонали"]]
    for _,r in read("depth").sort_values("layers").iterrows():
        depth.append([f"{r.layers} "+("слой" if r.layers==1 else "слоя"),
                      r.L0_WL_freqs.strip("[]"),r.L1_WL_freqs.strip("[]") or "—",fmt(r["diag_only_%"],2)+"%"])
    def verdict(mask):
        return "Да" if mask.all() else ("Частично" if mask.any() else "Нет")
    def percent_list(values):
        return " / ".join(fmt(v,1).replace("-", "−")+"%" for v in values)
    online = read("02_online")
    early = online.early_overlap_mean.lt(.4)
    higher = online["early_rel_diff_mean_%"].between(20,50)
    late = online["late_within_5%_frac"].eq(1)
    pairs = read("jaccard")
    deviation = (seeds.T_test/seeds.T_test.mean()-1).abs().max()
    energy = seeds.eta_clean.ge(.85)
    joint = energy & seeds.K_clean.between(4,6)
    excl = seeds.Excl_ratio_prereg.dropna()
    acts = read("03_activation").sort_values("seed")
    gelu = acts.loc[acts.activation=="gelu","shift_vs_relu_%"]
    square = acts[acts.activation=="square"]
    fast = square.T_test.lt(5500)
    sq_ok = fast & square.eta_eval.gt(.92)
    batch = read("07_batch").sort_values("seed")
    savings = -batch.loc[batch.batch_size==256,"steps_vs_fullbatch_%"]
    poly = read("08_poly").query("task=='a^2+ab+b'")
    low = poly.loc[poly.f_train==.3,"final_test_acc"].lt(.15)
    high = poly[poly.f_train==.6]
    transfer = high["T_test"].notna()
    win = t.between(9000,12000)
    checks = [
        ["Прогноз [4]","Проверка","Итог"],
        ["T_test от 9 до 12 тысяч",f"Архив {fmt(rt)}, у команды {win.sum()} из {n}",verdict(win)],
        ["ΔT ≥ 1 500 / ≥ 2 000",f"Архив {fmt(rt-rr)}, у команды {(gap>=1500).sum()}/{n} и {(gap>=2000).sum()}/{n}",verdict(pd.concat([gap>=1500,gap>=2000]))],
        ["Разброс до ±35%",f"Максимум {fmt(100*deviation,1)}% от среднего","Да" if deviation<=.35 else "Нет"],
        ["J < 0,25 для каждой пары",f"{len(pairs)} пар, максимум {fmt(pairs.J.max(),3)}",verdict(pairs.J<.25)],
        ["K от 4 до 6 и η ≥ 85%",f"Энергия {energy.sum()}/{n}, совместно {joint.sum()}/{n}",verdict(joint)],
        ["Рост Excluded ≥ 10⁴",f"Есть данные для {len(excl)} из {n} сидов",f"{(excl>=1e4).sum()} из {len(excl)} доступных"],
        ["Online < 40%, ошибка +20–50%",f"Пересечение {early.sum()}/{n}, ошибка {higher.sum()}/{n}","Изменён K"],
        ["Поздняя разность в пределах 5%",f"На всех замерах {late.sum()}/{n} сидов",verdict(late)],
        ["GELU в пределах ±15%",percent_list(gelu),f"{gelu.abs().le(15).sum()} из {len(gelu)}"],
        ["Квадрат до 5 500 и η > 92%",f"По времени {fast.sum()}/{len(fast)}, η = "+percent_list(square.eta_eval*100),f"{sq_ok.sum()} из {len(square)}"],
        ["B = 256 экономит 20–35%",percent_list(savings),verdict(savings.between(20,35))],
        ["Полином 30% / 60%",f"Acc < 15% у {low.sum()}/{len(low)}, порог при 60% у {transfer.sum()}/{len(high)}",verdict(pd.concat([low,transfer & (high.K_2d_pairs_85>12)]))],
    ]
    if use_runs:
        for index, values in ((1,t),(2,gap),(3,seeds.T_test),(4,pairs.J),(8,gelu),(10,savings)):
            if values.empty or values.isna().any():
                checks[index][2]="Нет данных" if values.count()==0 else "Не все данные"
        if late.empty or online["late_within_5%_frac"].isna().any():
            checks[7][1:]=["Нет позднего окна","Нет данных"]
        for i,v in ((2,t),(3,gap)):
            if v.isna().any():
                comparison[i][3]=f"{v.count()}/{len(v)} замеров"
    def check(title, field, predicate):
        values = seeds.get(field, pd.Series(dtype=float)).dropna()
        total = len(values)
        yes = int(predicate(values).sum())
        status = ("Нет данных" if not total else "Неполные данные" if total<n else "Частично" if 0<yes<total
                  else "Да" if yes==total else "Нет")
        checks.append([title, f"{yes} из {total} доступных" if total<n else f"{yes} из {n}", status])
    check("Плато 3 000 шагов после train", "plateau_possible", lambda x:x.eq(True))
    check("Test ≤ 10⁻⁵ и Acc ≥ 99,5%", "strict_generalized", lambda x:x.eq(True))
    check("Restricted < Test в 2 000–8 000", "dominance", lambda x:x.eq(True))
    check("Test / Restricted > 100 на 8 000", "ratio8000", lambda x:x.gt(100))
    check("Excluded без снижений", "excluded_drops", lambda x:x.eq(0))
    if use_runs and (cfg["base"]["steps"] < 40000 or cfg["base"]["p"] != 113):
        for row in checks[1:]:
            row[1:] = ["Вне исходного протокола","Не проверено"]
    params,plan = configurations(cfg,schedules)
    return dict(parameters=params,comparison=comparison,prereg=checks,depth_spectrum=depth,plan=plan)
