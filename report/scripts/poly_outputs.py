"""Extract only experiment 8 outputs, then cross-check them without executing notebook code."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from grokking.analysis import lab_metrics
from grokking.tasks import modular
from .archive_results import saved_table

SOURCE = Path("report/sources/colab_outputs_3.json")


def extract(path):
    cells = json.loads(Path(path).read_text())["cells"]
    def traces(i, j):
        html = "".join(cells[i]["outputs"][j]["data"]["text/html"])
        payload = html.rsplit("Plotly.newPlot(", 1)[1].split(",", 1)[1].lstrip()
        return json.JSONDecoder().raw_decode(payload)[0]

    evidence = {}
    for i, j, seed in [(57, 0, 100), (57, 3, 42), (61, 0, 100)]:
        curves = {t["name"].split("f=")[1]: [t["x"], t["y"]] for t in traces(i, j)}
        evidence[f"{i}:{seed}"] = dict(curves=curves, maps=[t["z"] for t in traces(i, j+1)[1:]])
    for i in (56, 60):
        evidence[str(i)] = {"outputs":[{"data":{"text/html":cells[i]["outputs"][0]["data"]["text/html"]}}]}
    return evidence


def collect(evidence):
    tables, modes = {}, []
    for depth, cell, name in [(1,56,"08_poly"), (2,60,"04_08_depth")]:
        df = saved_table(evidence, str(cell)).drop(columns="...", errors="ignore")
        df = df[df.task=="a^2+ab+b"]
        rows = []
        fractions = [.3,.6,.8] if depth==1 else [.6,.8]
        for seed in ([100,42] if depth==1 else [100]):
            data = evidence[f"{cell+1}:{seed}"]
            for frac, z in zip(fractions, data["maps"], strict=True):
                key = (depth, seed, frac)
                row, = df[(df.seed.astype(int)==seed)&(df.f_train.astype(float)==frac)].to_dict("records")
                if int(row.get("layers",1)) != depth:
                    raise ValueError(f"{key}: wrong depth")
                history = [dict(step=i) for i in range(0,40001,100)]
                for label, field in [("Test","test_loss"),("Train","train_loss"),
                                     ("Test Acc","test_acc"),("Train Acc","train_acc")]:
                    x,y = data["curves"][f"{frac} · {label}"]
                    np.testing.assert_array_equal(x, np.arange(0,40001,100))
                    for point,value in zip(history,y,strict=True):
                        point[field] = value
                metrics = lab_metrics(history)
                for field,value in metrics.items():
                    if field in row:
                        np.testing.assert_allclose(float(row[field]), np.nan if value is None else value,
                                                   atol=5.1e-7,rtol=1e-6,err_msg=f"{key}: {field}")
                energy = 10**np.asarray(z) - 1e-4
                np.testing.assert_allclose(energy.sum(),100)
                k = 1 + np.searchsorted(np.sort(energy.ravel())[::-1].cumsum(),85)
                if k != int(row.get("K_2d_85",row.get("K_2d_pairs_85"))):
                    raise ValueError(f"{key}: inconsistent K85")
                grid,mask = modular(113,"asym_poly",seed,frac)
                y = grid.targets
                mode = int(y[mask].mode().values)
                n = int((~mask).sum())
                hits = int((y[~mask]==mode).sum())
                correct = metrics["final_test_acc"]*n
                np.testing.assert_allclose(correct, round(correct),atol=1e-5)
                if depth==1:
                    modes.append(dict(seed=seed,fraction=frac,mode=mode,n_test=n,mode_acc=hits/n))
                rows.append(dict(row, **metrics, layers=depth, correct=round(correct), mode_correct=hits,
                                 n_test=n, best_test_acc=max(r["test_acc"] for r in history)))
        tables[name] = pd.DataFrame(rows)
    tables["mode"] = pd.DataFrame(modes)
    return tables


def import_poly(out):
    for name, table in collect(json.loads(SOURCE.read_text())).items():
        table.to_csv(out/(name+".csv"),index=False)


if __name__ == "__main__":
    import sys
    evidence = extract(sys.argv[1])
    for name, table in collect(evidence).items():
        print(name,table.filter(items=["seed","f_train","final_train_acc","final_test_acc","correct","mode_correct","n_test","T_test"]).to_string(index=False))
    SOURCE.write_text(json.dumps(evidence,ensure_ascii=False,separators=(",",":")))
