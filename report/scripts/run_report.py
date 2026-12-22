"""Generate a fresh report from a single LAB experiment grid."""
from collections import Counter
import json
from pathlib import Path
import tempfile

import pandas as pd
import torch

from grokking.engine import choose_device
from run_lab import run, smoke_config, compatible_config
from . import from_runs
from .build_report import tables, render


def report_text(cfg, rows, archive, partial):
    b=cfg["base"]
    def count(section, key="T_test"):
        series=rows[str(section)]
        return f"{sum(x[key] is not None for x in series)} из {len(series)}"

    def average(key):
        x=pd.Series([r[key] for r in rows["1"]],dtype=float).dropna()
        return f"{x.mean():.0f} ± {x.std():.0f}" if len(x)>1 else "недостаточно данных"

    def compare(key):
        return "  •  ".join(f"{r['seed']} → {r[key] if r[key] is not None else 'н/д'}"
                            for r in rows["1"])

    wd=Counter(r["WD"] for r in rows["5"] if r["T_test"] is not None)
    pairs=Counter(r["WD"] for r in rows["5"])
    delays={(r["seed"],r["warmup_steps"],r["scheduler"]):r["T_test"] for r in rows["6"]}
    deltas=[]
    for (seed,w,k),a in delays.items():
        other=delays.get((seed,w,"Cosine"))
        if k=="Constant" and a is not None and other is not None:
            deltas.append(other-a)
    tag="Проверка кода · вне основного протокола" if b["steps"]!=40000 or b["p"]!=113 else "Результаты повторного анализа"
    source=("Отдельный комплект весов из --archive-runs." if archive else
            "Повторное представление той же серии на сетке снимков. Эти наблюдения не являются независимыми повторами.")
    pages=[]
    def page(title,*lines):
        pages.append(f"# {title}\n@{len(pages)+1:02d}   /   {tag}\n"+"\n\n".join(lines))
    page("Гроккинг на модульном сложении",
         f"> Модуль {b['p']}, бюджет {b['steps']} обновлений. Порог Test Loss ≤ 0,1 прошли {count(1)} моделей.",
         "Проверяем, становится ли алгоритм сложения заметен в проекции на частоты суммы до того, как модель обобщает на отложенных парах.",
         f"Парных измерений опережения — {count(1,'Delta_T')}. Среднее и выборочное стандартное отклонение по доступным парам — {average('Delta_T')} шагов.",
         "{{milestones}}","Устойчивость означает, что потеря оставалась не выше 0,1 в течение 1 000 шагов. «н/д» означает отсутствие наблюдения или недостижение порога за выделенный бюджет.")
    page("Методика и параметры","{{parameters}}",
         "Обычные метрики пересчитаны из истории обучения. Для спектральных метрик снимки загружаются заново. Готовые таблицы ноутбуков не участвуют.",
         "Один сид определяет и начальные веса, и разбиение. Изменение результата нельзя приписать только одному из этих факторов.")
    page("1. Опережение Restricted Loss","{{comparison}}","{{paired}}",
         "Для парной разности обе потери измерены на одних снимках. Проекция использует числовые классы ответа. История обучения может включать дополнительный класс.",
         "Шаги опережения по сидам",compare("Delta_T"))
    page("2. Ранний поиск частот","{{early}}",
         "Число частот взято из финального отбора. Сами частоты выбираются по текущим весам. Поэтому сравнение частично зависит от знания финала.",
         "## Контроль запоминания","{{control}}",
         "В контроле правильный ответ известен только на обучающих парах. Проекция по суммам может распределять сигнал между разными примерами.")
    page("3–4. Активации и глубина","{{activation}}",
         "T_R измеряется по снимкам, T_test по истории. Выходы считаются после первого пересечения порога. Пик — максимальная последующая потеря в истории. Для square_clip1 ограничивается норма градиента.",
         "## Глубина модели","{{depth}}","Точность L0 измеряется после первого блока через общую выходную матрицу. При добавлении блока растёт и число параметров.")
    page("5. Регуляризация AdamW","{{decay_effect}}",
         "Порог Test Loss ≤ 0,1 достигнут в следующих условиях.",
         "  •  ".join(f"WD {w:g} — {wd[w]}/{pairs[w]}" for w in sorted(pairs)),
         "Топ-4 обозначает долю энергии четырёх ведущих частот выхода MLP. Результаты фильтрации каждого ответа по классам приведены на странице 12.")
    page("6–7. Расписание и размер батча","{{lr}}",
         f"Сдвиг равен T_cos − T_const. Среди {len(deltas)} пар с двумя достигнутыми порогами Cosine прошёл порог раньше в {sum(x<0 for x in deltas)} случаях.",
         "## Размер батча","{{batch}}",
         "В каждой паре первым указан сид 42, вторым 100. η — доля энергии выбранных частот. Эпохи вычислены по числу обработанных примеров. Мини-батчи и полный батч имеют разную длительность разогрева.")
    page("8. Перенос на полином","Проверяем перенос на (a² + ab + b) по тому же модулю. Мода рассчитана только на обучающей части каждого разбиения.",
         "{{poly}}",f"Порог Test Loss прошли {count(8)} моделей. K₈₅ обозначает число двумерных пар частот, достаточных для 85% энергии логитов.")
    page("Проверка ставок","{{prereg}}",
         "Для опережения используем общую сетку снимков. Разброс времени перехода рассчитываем по истории. Ставки и исходные ограничения приведены в report/pre-registration.md.")
    page("Границы проверки",
         "В отчёт входят только условия, для которых найдены подходящие файлы. Список источников, вариантов и числа снимков записан в current/manifest.json.",
         f"Пропущенные условия расписания — {partial}. При отсутствии пары сдвиг не вычисляется.",
         "Шаг первого пересечения зависит от частоты измерений. Отсутствие пересечения не заменяется последним шагом. Повторно используемые базовые модели не добавляют независимых наблюдений.",
         "Столбцы статьи и опорной модели относятся к Nanda et al. (2023), Progress Measures for Grokking via Mechanistic Interpretability, и reference/progress.pt. Их значения не переобучаются.",
         "https://arxiv.org/abs/2301.05217",
         "## Что делалось с помощью LLM",
         "Мы использовали ChatGPT для написания и проверки кода, сборки таблиц из сохранённых запусков, подготовки текста шаблона и вёрстки PDF-отчёта.")
    page("Сиды и частоты","{{seeds}}","{{online}}","{{depth_spectrum}}",
         "E — отношение максимальной Excluded Loss на шагах 2 000–12 000 к минимуму на шагах 500–2 000. При пустом наборе чистых частот для проекции используется спектр логитов.")
    page("Регуляризация и расписания","{{wd}}","{{wd_signal}}",
         "Случ. и SD — средняя точность и стандартное отклонение по 32 случайным четвёркам. Фильтр оставляет четыре ведущие частоты.",
         "{{lr_detail}}")
    page("Конфигурации экспериментов","{{plan}}","Полная конфигурация сохранена в config.json. Сиды и размеры батчей приведены для данного запуска.")
    page("Сравнение на сетке снимков",source,"{{archive_seeds}}","{{archive_batch}}",
         "T и R — первые снимки, на которых обычная и ограниченная потери достигли порога. Для батчей приведена итоговая точность на тесте.")
    return "\n---\n".join(pages)


def generate(args):
    cfg=json.loads(Path("configs/lab.json").read_text())
    if args.smoke:
        cfg=smoke_config(cfg)
    device=str(choose_device(args.device))
    if device=="cpu":
        torch.set_num_threads(1)
    root=args.runs or Path("runs/report_smoke" if args.smoke else "runs/reproduction")
    if args.source=="runs" and not args.runs and not root.exists() and not args.smoke:
        root=Path("runs/lab")
    root=root.resolve()
    if args.source=="runs" and not (root/"config.json").is_file() and (root/"lab").is_dir():
        root=root/"lab"
    if args.source=="runs" and (root/"config.json").exists():
        saved=json.loads((root/"config.json").read_text())
        if not args.smoke and compatible_config(saved,smoke_config(cfg)):
            cfg=smoke_config(cfg)
        elif not compatible_config(saved,cfg):
            raise ValueError(f"{root}: config.json отличается от конфигурации LAB")
    target=args.output or Path("report/generated")/args.source
    for folder in [root]+([args.archive_runs.resolve()] if args.archive_runs else []):
        if target.resolve()==folder or folder in target.resolve().parents:
            raise ValueError("Каталог отчёта должен находиться вне каталога весов.")
    if not args.tables_only and not args.check:
        from . import pdf_layout  # Fail before a long training job if PDF dependencies are missing.
    if args.source=="train":
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"Для обучения с нуля укажите пустую --runs. Найдены файлы в {root}")
        run(cfg,root,"12345678",device,train_only=True)
    jobs,omitted=from_runs.plan(root,cfg,partial_lr=args.allow_partial_lr)
    historical=None
    if args.archive_runs:
        historical,_=from_runs.plan(args.archive_runs,cfg,"127")
    print(f"Условий {len(jobs)}, файлов моделей {len(set(j[4] for j in jobs))}, пропусков {len(omitted)}")
    if args.check:
        for item in omitted:
            print("Пропуск:",item)
        return
    if target.exists() and not target.is_dir():
        raise ValueError(f"{target} не является каталогом")
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)
        current,old=stage/"current",stage/"checkpoints"
        old.mkdir()
        rows=from_runs.analyze(jobs,cfg,current,device)
        alt=from_runs.analyze(historical,cfg,stage/"secondary",device) if historical else rows
        from_runs.checkpoint_view(alt,old)
        from_runs.controls(cfg,old)
        (stage/"config.json").write_text(json.dumps(cfg,indent=2))
        (stage/"omitted.json").write_text(json.dumps(omitted,ensure_ascii=False,indent=2))
        generated=tables(stage/"unused",{},src=current,old=old,cfg=cfg)
        for data in generated.values():
            for row in data:
                for i,v in enumerate(row):
                    if pd.isna(v) or str(v).lower() in ("nan","nan%","nan / nan","nan% / nan%","nan ± nan"):
                        row[i]="н/д"
        doc=report_text(cfg,rows,bool(historical),len(omitted))
        render(doc,generated,current,stage,stage/"C4_filled.md",args.tables_only)
        if target.exists() and any(target.iterdir()):
            target=Path(tempfile.mkdtemp(prefix=target.name+"-",dir=target.parent))
        stage.rename(target)
    print(f"Готово: {target.resolve()}")
