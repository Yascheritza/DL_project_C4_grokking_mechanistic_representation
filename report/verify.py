"""Rebuild report tables without existing results and compare every published cell."""
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def verify():
    project = Path(__file__).resolve().parents[1]
    out = Path("report/results/current")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for folder in ("report/scripts","grokking"):
            shutil.copytree(project/folder, root/folder, ignore=shutil.ignore_patterns("__pycache__"))
        for file in ("configs/lab.json", "reference/progress.pt", "report/__init__.py",
                     "report/__main__.py", "report/report.md",
                     "report/sources/archive_outputs.json", "report/sources/colab_outputs.json",
                     "report/sources/colab_outputs_2.json","report/sources/colab_outputs_3.json"):
            (root/file).parent.mkdir(exist_ok=True,parents=True)
            shutil.copy2(project/file,root/file)
        incoming = project/"report/results/incoming"
        if incoming.exists():
            shutil.copytree(incoming,root/"report/results/incoming")
        subprocess.run([sys.executable,"-m","report","--tables-only"],cwd=root,check=True,
                       stdout=subprocess.DEVNULL)
        def tables(base):
            result={}
            for path in (base/out).glob("table_*.csv"):
                with path.open(encoding="utf-8",newline="") as stream:
                    result[path.name]=list(csv.reader(stream))
            return result
        actual, expected = tables(root), tables(project)
        if len(actual)!=22:
            raise SystemExit(f"Ожидалось 22 таблицы, собрано {len(actual)}")
        mismatch=sorted(k for k in actual.keys() | expected.keys() if actual.get(k)!=expected.get(k))
        if mismatch:
            raise SystemExit("Отличаются или отсутствуют файлы: "+", ".join(mismatch))
        print(f"Совпали все {len(actual)} таблицы. Готовые CSV при сборке не использовались.")


if __name__=="__main__":
    verify()
