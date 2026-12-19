"""Small CPU regression suite. Optional accelerators are detected at runtime."""

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import grokking as g
from grokking import tasks
from grokking.analysis import clusters, projections
from grokking.engine import predictions

SMALL = dict(width=16, random_state=17, device="cpu", plot=False, test_size=9)
CASES = [(g.modular, dict(p=7, operation=op)) for op in ("add", "subtract", "x2xyy2", "rand")]
for fn, kwargs in [
    (g.addition, {}),
    (g.skip_trigram, dict(length=5, classes=3)),
    (g.induction, dict(length=15, span=3, repeats=3, vocab=8)),
]:
    CASES.extend((fn, dict(kwargs, size=size, batch_size=4)) for size in (None, 9))


class Classifier(torch.nn.Module):
    """Non-transformer with stateful and stochastic layers."""

    def __init__(self, vocab, outputs, **kwargs):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, outputs)
        self.bn = torch.nn.BatchNorm1d(outputs)
        self.dropout = torch.nn.Dropout()

    def forward(self, tokens):
        return self.dropout(self.bn(self.embed(tokens).mean(1)))


class TestLab(unittest.TestCase):
    def test_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            for folder in (a, b):
                g.modular(p=7, steps=2, output=folder, checkpoint_every=1, **SMALL)
            for interval in (None, 1):
                with self.assertRaises(ValueError):
                    g.resume(b / "run.pt", 1, output=a, checkpoint_every=interval, plot=False, device="cpu")
            g.resume(a / "run.pt", 1, output=a, checkpoint_every=1, plot=False, device="cpu")
            self.assertEqual(len(g.checkpoints(a, device="cpu", plot=False)), 4)
            g.load(b / "step_00000001.pt", "cpu").save(a / "step_00000001.pt", weights_only=True)
            with self.assertRaises(ValueError):
                g.checkpoints(a, device="cpu", plot=False)

    def test_numpy_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = g.sweep(
                g.modular, "weight_decay", np.linspace(0, 1, 2),
                p=7, steps=1, output=tmp, **SMALL,
            )
            for i, run in enumerate(runs.values()):
                path = Path(tmp) / f"run_{i:03}/run.pt"
                self.assert_same(run, g.load(path, "cpu"))
                self.assertEqual(g.resume(path, 1, device="cpu", plot=False).step, 2)
            path = Path(tmp) / "direct.pt"
            direct = g.modular(p=7, weight_decay=np.float64(0.1), steps=1, **SMALL)
            direct.save(path)
            self.assert_same(direct, g.load(path, "cpu"))
            seeds = g.sweep(g.modular, "random_state", np.arange(2), p=7, steps=1, **SMALL)
            self.assertEqual([r.config["random_state"] for r in seeds.values()], [0, 1])

    def test_evaluate_modes(self):
        r = g.modular(p=7, model_factory=Classifier, steps=1, **SMALL)
        m = r.model.train()
        m.embed.eval()
        batch = g.make_data(**r.config["data"]).test
        before = m.bn.num_batches_tracked.item()
        self.assertEqual(g.evaluate(m, batch, r.config, {}), g.evaluate(m, batch, r.config, {}))
        with self.assertRaises(ZeroDivisionError):
            g.evaluate(m, batch, r.config, {"bad": lambda z, y: 1 / 0})
        self.assertEqual(m.bn.num_batches_tracked.item(), before)
        self.assertTrue(m.training and m.dropout.training and m.bn.training)
        self.assertFalse(m.embed.training)

    def test_custom_projections(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = g.modular(p=7, model_factory=Classifier, steps=1, output=tmp, checkpoint_every=1, **SMALL)
            grid, mask = tasks.modular(random_state=17, **r.config["params"])
            expected = projections(r.model(grid.tokens)[:, :7], mask, [1])
            result = g.analyze_run(r, keys=[1], details=False, plot=False)
            self.assertAlmostEqual(result["trig_loss"], expected["trig_loss"])
            self.assertIn("cos_coeffs", g.snapshot(result, show=False))
            rows = g.checkpoints(tmp, device="cpu", model_factory=Classifier, keys=[1], plot=False)
            self.assertEqual(rows[-1]["trig_loss"], result["trig_loss"])

    def assert_same(self, a, b):
        self.assertEqual(a.history, b.history)
        for k, v in a.model.state_dict().items():
            self.assertTrue(torch.equal(v, b.model.state_dict()[k]), k)

    def test_all_presets_resume_and_repeat(self):
        for fn, params in CASES:
            with self.subTest(fn=fn.__name__, params=params), tempfile.TemporaryDirectory() as tmp:
                opts = {**SMALL, **params}
                a = fn(steps=5, **opts)
                self.assert_same(a, fn(steps=5, **opts))
                b = fn(steps=2, output=tmp, checkpoint_every=1, **opts)
                path = Path(tmp) / "run.pt"
                self.assert_same(b, g.load(path, "cpu"))
                self.assert_same(a, g.resume(path, 3, device="cpu", plot=False))
                self.assertTrue(np.isfinite(a.history[-1]["test_loss"]))
                self.assertFalse(
                    torch.equal(
                        a.model.embed.W_E,
                        g.load(Path(tmp) / "step_00000000.pt", "cpu").model.embed.W_E,
                    )
                )

    def test_randomness(self):
        torch_state, py_state, np_state = (
            torch.get_rng_state(),
            random.getstate(),
            np.random.get_state(),
        )

        def consume(*args):
            random.random()
            np.random.rand()
            torch.rand(3)

        a = g.modular(p=7, steps=2, callback=consume, **SMALL)
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        self.assertEqual(py_state, random.getstate())
        np.testing.assert_equal(np_state, np.random.get_state())
        b = g.modular(p=7, steps=2, **{**SMALL, "random_state": 18})
        self.assertFalse(torch.equal(a.model.embed.W_E, b.model.embed.W_E))
        self.assert_same(a, g.modular(p=7, steps=2, **SMALL))

    def test_grid(self):
        for p in (4, 7, 11):
            a, mask = tasks.modular(p, "rand", 2, 0.3)
            b, _ = tasks.modular(p, "rand", 2, 0.8)
            self.assertTrue(torch.equal(a.targets, b.targets))
            self.assertEqual(mask.sum(), int(p * p * 0.3))
            self.assertTrue((a.tokens[:, -1] == p).all())
            grid, _ = tasks.modular(p, "x2xyy2", 2, 0.3)
            x, y, _ = grid.tokens.T
            self.assertTrue(torch.equal(grid.targets, (x * x + x * y + y * y) % p))

    def test_arithmetic(self):
        for n in (1, 3, 5):
            batch = tasks.digits(50, torch.Generator().manual_seed(7), n)
            for x, t in zip(batch.tokens, batch.targets):

                def num(seq):
                    return int("".join(map(str, seq.tolist())))

                self.assertEqual(num(x[:n]) + num(x[n + 1 : 2 * n + 1]), num(t[t != -100]))
                self.assertTrue(torch.equal(x[1:][t[:-1] != -100], t[t != -100]))

    def test_induction(self):
        batch = tasks.induction(11, torch.Generator().manual_seed(7), 25, 9, 5, 3)
        mask = batch.targets != -100
        self.assertTrue((mask.sum(1) == 8).all())
        self.assertTrue(torch.equal(batch.targets[mask], batch.tokens.roll(-1, 1)[mask]))
        model = g.induction(steps=0, length=25, span=5, vocab=9, batch_size=2, **SMALL).model
        z, y, loss = predictions(model, batch)
        self.assertEqual(len(y), 88)
        torch.testing.assert_close(loss.mean(), torch.nn.functional.cross_entropy(z, y))
        for block in model.blocks:
            block.attn.W_O.data.zero_()
        expected = (model.embed.W_E.T[batch.tokens] + model.pos_embed.W_pos) @ model.unembed.W_U
        torch.testing.assert_close(model(batch.tokens), expected)

    def test_spectrum(self):
        for p in (2, 5, 8, 11):
            b = g.basis(p)
            torch.testing.assert_close(b @ b.T, torch.eye(p, dtype=torch.double))
            v = torch.arange(p)
            y = (v[:, None] + v).flatten() % p
            z = torch.randn(
                p * p, p, dtype=torch.double, generator=torch.Generator().manual_seed(3)
            )
            train = torch.arange(p * p) % 3 == 0
            keys = list(range(1, p // 2 + 1))
            out = projections(z, train, keys)
            for k in keys:
                phase = (y[:, None] - v).double() * 2 * torch.pi * k / p
                cube = phase.cos()
                cube /= cube.norm()
                coef = (cube * z).sum()
                torch.testing.assert_close(coef, out["cos_coeffs"][k - 1])
                comp = b[2 * k - 1 : 2 * k + 1, y].T / p**0.5
                for dim, part in [("2D", comp @ (comp.T @ z)), ("3D", coef * cube)]:
                    ce = torch.nn.functional.cross_entropy((z - part)[train], y[train])
                    self.assertAlmostEqual(float(ce), out["excluded_loss_" + dim][k - 1], places=11)
            a = clusters(torch.stack([b[-1, y], torch.ones_like(y)], 1), b)
            self.assertEqual(a["neuron_freqs"].tolist(), [p // 2, -1])

    def test_analysis_and_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = g.modular(p=7, steps=3, analyze=True, output=tmp, checkpoint_every=2, **SMALL)
            curves = g.checkpoints(tmp, plot=False, device="cpu")
            self.assertEqual([x["step"] for x in curves], [0, 2, 3])
            self.assertEqual(curves[-1]["trig_loss"], r.analysis["trig_loss"])
            self.assertIn("heads", g.snapshot(r.analysis, show=False))
            self.assertIn("cos_sim", g.progress(curves, show=False))
            self.assertTrue(all(not m._forward_hooks for m in r.model.modules()))

    def test_lookup_and_custom_metrics(self):
        x = g.skip_trigram(
            steps=2, model_factory=g.SkipLookup, metrics={"peak": lambda z, y: z.max()}, **SMALL
        )
        self.assertIn("test_peak", x.history[0])

    def test_dropout_random_state(self):
        class WithDropout(g.Transformer):
            def forward(self, tokens):
                return torch.nn.functional.dropout(
                    super().forward(tokens), p=0.2, training=self.training
                )

        opts = dict(**SMALL, model_factory=WithDropout, p=11)
        with tempfile.TemporaryDirectory() as tmp:
            a = g.modular(steps=5, **opts)
            g.modular(steps=3, output=tmp, **opts)
            b = g.resume(
                Path(tmp) / "run.pt", 2, model_factory=WithDropout, device="cpu", plot=False
            )
            self.assert_same(a, b)

    def test_causality_and_hooks(self):
        model = g.addition(digits=3, steps=0, batch_size=4, **SMALL).model
        batch = tasks.digits(5, torch.Generator().manual_seed(7), 3)
        changed = batch.tokens.clone()
        changed[:, -3:] = (changed[:, -3:] + 1) % 10
        with torch.no_grad():
            original = model(batch.tokens)
            torch.testing.assert_close(original[:, :-3], model(changed)[:, :-3])
            with g.capture(model) as cache:
                torch.testing.assert_close(original, model(batch.tokens))
                self.assertIn("blocks.0.attn.hook_result", cache)
        self.assertTrue(all(not m._forward_hooks for m in model.modules()))

    def test_reference(self):
        root = Path(__file__).parent / "reference"
        data = g.load_analysis(root / "progress.pt")
        self.assertEqual(len(data["rows"]), 400)
        self.assertEqual(data["reference"]["key_freqs"], [14, 35, 41, 42, 52])
        self.assertEqual(len(data["rows"][0]["excluded_loss_3D"]), 56)
        self.assertEqual(data["reference"]["test_acc"], 1.0)
        self.assertEqual(len(g.snapshot(g.load_analysis(root / "snapshot.pt"), show=False)), 8)

    def accelerator(self, device):
        for fn, kw in CASES:
            r = fn(steps=2, **{**SMALL, **kw, "device": device})
            self.assertTrue(np.isfinite(r.history[-1]["test_loss"]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.accelerator("cuda")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps(self):
        self.accelerator("mps")


if __name__ == "__main__":
    unittest.main()
