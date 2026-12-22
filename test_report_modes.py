"""Small end-to-end regression for the checkpoint and fresh-training reports."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from report.__main__ import main


class ReportModes(unittest.TestCase):
    def invoke(self, *args):
        with patch("sys.argv", ["report","--device","cpu","--tables-only",*map(str,args)]), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main()

    def test_roundtrip(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)
            root=folder/"models"
            first=folder/"fresh"
            second=folder/"repeat"
            train=("--source","train","--smoke","--runs",root,"--output",first)
            replay=("--source","runs","--runs",root,"--output",second)
            self.invoke(*train)
            with self.assertRaisesRegex(ValueError,"пустую"):
                self.invoke(*train)
            def tables(path):
                return {f.name:f.read_bytes() for f in (path/"current").glob("table_*.csv")}
            def times():
                return {p:p.stat().st_mtime_ns for p in root.rglob("*")}
            before=times()
            with patch("report.scripts.run_report.run",side_effect=AssertionError("training")), \
                    patch("torch.optim.AdamW.step",side_effect=AssertionError("optimizer")):
                self.invoke(*replay)
                self.assertEqual(before,times())
                self.assertEqual(len(tables(first)),22)
                self.assertEqual(tables(first),tables(second))
                models=json.loads((first/"current/manifest.json").read_text())
                self.assertEqual({j["section"] for j in models},set("12345678"))
                self.assertEqual(len({j["path"] for j in models}),45)
                self.assertEqual(sum(j["section"] == "6" for j in models),8)
                self.assertFalse((second/"C4_report.pdf").exists())
                snapshot=root/"seed_42/L1_relu_wd1_w10/step_00000005.pt"
                moved=snapshot.rename(folder/"hold.pt")
                with self.assertRaisesRegex(ValueError,"снимков"):
                    self.invoke(*replay,"--check")
                moved.rename(snapshot)
                (root/"seed_42/L1_relu_wd1_w2_cos").rename(folder/"hold")
                with self.assertRaisesRegex(ValueError,"№6"):
                    self.invoke(*replay,"--check")
                self.invoke(*replay,"--allow-partial-lr","--check")
                self.assertEqual(tables(first),tables(second))
