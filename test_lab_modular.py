"""Small CPU checks for the extracted LAB experiments."""

import ast
import json
import tempfile
import unittest
from pathlib import Path

import torch

import grokking as g
from grokking.analysis import analyze_model, cached_trajectory, first_step, freq_energy_map, lock_step
from grokking.experiments import train_from_baseline


class ModularLabTests(unittest.TestCase):
    def test_square_clip_per_update_resume_and_reuse(self):
        from grokking.experiments import reuse_modular_run
        from grokking.engine import gradient_norm
        from unittest.mock import patch
        opts = dict(p=11, width=16, activation="square", random_state=42,
                    device="cpu", every=2, checkpoint_every=2, show_progress=False)
        limit = 1e-4
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plain, _, _ = reuse_modular_run(root, root/"plain", steps=4, **opts)
            with patch("torch.nn.utils.clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip:
                run, _, _ = reuse_modular_run(root, root/"clip", steps=4, max_grad_norm=limit, **opts)
                self.assertEqual(clip.call_count, 4)
            self.assertNotEqual(run.run_id, plain.run_id)
            self.assertGreater(run.history[-1]["grad_norm"], limit)
            self.assertLessEqual(gradient_norm(run.model), limit*1.001)
            loaded, _, status = reuse_modular_run(root, root/"other", steps=4, **opts)
            self.assertEqual((status, loaded.run_id), ("loaded", plain.run_id))
            resumed, _, status = reuse_modular_run(root, root/"clip", steps=6, max_grad_norm=limit, **opts)
            self.assertEqual(status, "resumed")
            full = g.modular(steps=6, **opts, output=root/"full", plot=False, max_grad_norm=limit)
            for a,b in zip(resumed.model.parameters(), full.model.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            for bad in (0,-1,float("inf"),float("nan")):
                with self.assertRaises(ValueError):
                    g.modular(steps=1, max_grad_norm=bad, **opts)

    def test_wd_readout_control_and_load_only(self):
        from grokking.experiments import saved_wd_spectra
        from grokking.analysis import wd_spectrum
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = dict(seeds=[42], depths=[1], decay=[0.], p=11, width=16,
                        steps=4, every=1, checkpoint_every=2, device="cpu")
            self.assertEqual(saved_wd_spectra(root, **opts), [])
            self.assertFalse(list(root.rglob("*.pt")))
            run = g.modular(p=11, width=16, random_state=42, steps=4,
                            every=1, checkpoint_every=2, weight_decay=0.,
                            output=root/"existing", device="cpu", plot=False, show_progress=False)
            row, = saved_wd_spectra(root, **opts)
            self.assertEqual(len(row["top4_freqs"]), 4)
            self.assertAlmostEqual(sum(row["readout_shares"]), 1.)
            result = g.analyze_run(run,plot=False,all_frequencies=False)
            result["neuron_freqs"].fill_(-1)
            result["logits"].zero_()
            result["logits"][result["train_mask"]] = 20.
            q = wd_spectrum(result)
            self.assertEqual(q["clean_freqs"], [])
            self.assertIsNone(q["class_clean_acc"])
            self.assertEqual(q["class_top4_acc"],q["class_full_acc"])
            self.assertAlmostEqual(q["class_random_acc"],q["class_full_acc"])

    def test_notebook_uses_imports(self):
        path = Path(__file__).with_name("LABB.ipynb")
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] == "code":
                tree = ast.parse("".join(cell["source"]))
                self.assertFalse(any(isinstance(n, (ast.FunctionDef, ast.Lambda)) for n in ast.walk(tree)))

    def test_reuse_across_experiments(self):
        from grokking.experiments import weight_decay_run, layernorm_run
        opts = dict(p=7, width=8, device="cpu", show_progress=False, random_state=42,
                    steps=4, every=1, checkpoint_every=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "exp1_seeds" / "seed_42"
            baseline = g.modular(**opts, output=base, plot=False)
            for wd in (0., 1., 2.):
                run, source = weight_decay_run(root, weight_decay=wd, **opts)
                self.assertEqual(source == base, wd == 1.)
                self.assertEqual(run.config["weight_decay"], wd)
                self.assertEqual(weight_decay_run(root, weight_decay=wd, **opts)[0].run_id, run.run_id)
            reused, _, source = layernorm_run(root / "exp6_layernorm", root=root,
                operation="add", fraction=.3, layers=1, norm=False, **dict(opts, checkpoint_every=1))
            self.assertEqual(source, base)
            self.assertEqual(reused.run_id, baseline.run_id)
            self.assertNotEqual(weight_decay_run(root, weight_decay=1., **dict(opts, random_state=100))[0].run_id,
                                baseline.run_id)

    def test_two_layer_weight_decay(self):
        from grokking.experiments import layernorm_run, weight_decay_run
        opts = dict(p=7, width=8, device="cpu", show_progress=False, random_state=42,
                    steps=4, every=1, checkpoint_every=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            single, _ = weight_decay_run(root, weight_decay=1., **opts)
            base, _, folder = layernorm_run(root / "exp6_layernorm", root=root,
                operation="add", fraction=.3, layers=2, norm=False, **opts)
            self.assertNotEqual(base.run_id, single.run_id)
            for wd in (0., .1, .5, 1.):
                run, source = weight_decay_run(root, weight_decay=wd, layers=2, **opts)
                self.assertNotEqual(source, folder)
                self.assertNotEqual(run.run_id, base.run_id)
                self.assertIn(root / "exp5_weight_decay", source.parents)
                self.assertEqual(weight_decay_run(root, weight_decay=wd, layers=2, **opts)[0].run_id, run.run_id)
                self.assertEqual(run.config["weight_decay"], wd)
                self.assertEqual(len(run.model.blocks), 2)
                self.assertFalse(run.config["network"]["norm"])
                self.assertGreater(run.history[-1]["grad_norm"], 0)
                self.assertEqual(run.history[0], base.history[0])

    def test_weight_decay_skips_partial_layernorm_run(self):
        from grokking.experiments import weight_decay_run
        opts = dict(p=7, width=8, device="cpu", show_progress=False, random_state=42,
                    every=1, checkpoint_every=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "exp6_layernorm" / "partial"
            partial = g.modular(**opts, steps=2, output=old, plot=False)
            run, _ = weight_decay_run(root, weight_decay=1., steps=4, **opts)
            self.assertNotEqual(run.run_id, partial.run_id)

    def test_reuse_partial_and_history_only(self):
        from grokking.experiments import weight_decay_run
        opts = dict(p=7, width=8, device="cpu", show_progress=False, random_state=42,
                    steps=4, every=1, checkpoint_every=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "exp1_seeds" / "seed_42"
            short = g.modular(**dict(opts, steps=2), output=old, plot=False)
            run, source = weight_decay_run(root, weight_decay=1., **opts)
            self.assertEqual(run.run_id, short.run_id)
            self.assertEqual(g.load(old / "run.pt").step, 2)
            reference = g.modular(**opts, output=root / "reference", plot=False, track_grad_norm=True)
            self.assertEqual(run.history[:len(short.history)], short.history)
            self.assertEqual(run.history[len(short.history):], reference.history[len(short.history):])
            torch.testing.assert_close(run.model.state_dict(), reference.model.state_dict(), rtol=0, atol=0)
            only = g.modular(**dict(opts, checkpoint_every=None), weight_decay=0., output=root / "only", plot=False)
            self.assertEqual(weight_decay_run(root, weight_decay=0., **opts)[0].run_id, only.run_id)

    def test_shared_lab_metrics(self):
        from grokking.analysis import lab_metrics
        history = [dict(step=100*i, test_loss=y, train_loss=1e-4, train_acc=1., test_acc=.96)
                   for i, y in enumerate([1., .08, .3, .4] + [.05]*11 + [.2])]
        curve = [dict(step=t, test_loss=loss, trig_loss_test=rl, excluded_loss_2D_full=ex)
                 for t, loss, rl, ex in [(0, 3., 3., 4.), (500, .4, .3, .5),
                                         (1000, .3, .1, 1.), (1500, .1, .05, 2.),
                                         (2000, .05, .02, 4.), (12500, .01, .01, 7.)]]
        metrics = lab_metrics(history, curve)
        self.assertEqual((metrics["T_test"], metrics["T_stable"], metrics["N_exits"]), (100, 400, 2))
        self.assertEqual((metrics["T_test_ckpt"], metrics["T_R"], metrics["Delta_T"]), (1500, 1000, 500))
        self.assertEqual((metrics["Excl_ratio_prereg"], metrics["Excl_ratio_global"]), (8., 14.))
        self.assertEqual(metrics["checkpoint_every"], "irregular")
        self.assertIsNone(lab_metrics(history, curve[-1:])["T_R"])
        self.assertIsNone(lab_metrics(history[:14])["T_stable"])

    def test_progress_uses_test_restriction(self):
        run = g.modular(p=7, width=8, steps=1, device="cpu", plot=False, show_progress=False)
        row = g.analyze_run(run, keys=[1], plot=False, details=False)
        row.update(trig_loss=7., trig_loss_test=2., ratio=123.)
        figs = g.progress([row], show=False)
        self.assertEqual(figs["Restricted loss"].data[0].name, "trig_loss_test")
        self.assertEqual(figs["Restricted loss"].data[0].y[0], 2.)
        self.assertEqual(figs["Test / restricted loss"].data[0].y[0], row["test_loss"]/2.)

    def test_thresholds(self):
        rows = [dict(step=0, loss=1, acc=0), dict(step=5, loss=0.1, acc=0.9)]
        self.assertEqual(first_step(rows, "loss"), 5)
        self.assertEqual(first_step(rows, "acc", 0.9, above=True), 5)
        self.assertIsNone(first_step(rows, "loss", 0.01))
        self.assertEqual(lock_step([0, 5, 10], [1, 0, 1]), 10)
        self.assertEqual(freq_energy_map(torch.eye(5)), {1: 0.5, 2: 0.5})

    def test_training_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for layers, options in [(1, dict(batch_size=8)), (1, dict(fraction=0.6)), (2, dict(fraction=0.6))]:
                poly = "fraction" in options
                folder = root / f"{layers}_{poly}"
                base = folder / "base"
                out = folder / "experiment"
                g.modular(p=7, width=8, layers=layers, activation="square" if not poly else "relu",
                          device="cpu", plot=False, steps=1, checkpoint_every=1, output=base)
                args = dict(device="cpu", steps=2, every=1, checkpoint_every=1, **options)
                run, data, _ = train_from_baseline(base, out, **args)
                restored, _, status = train_from_baseline(base, out, **args)
                self.assertEqual(status, "loaded")
                self.assertEqual(run.history, restored.history)
                torch.testing.assert_close(run.model.state_dict(), restored.model.state_dict(), rtol=0, atol=0)
                final = analyze_model(run.model, *data)
                lens = analyze_model(run.model, *data, layerwise=True)
                self.assertEqual(len(lens["lens"]), layers)
                torch.testing.assert_close(final["pair_E"], lens["lens"][-1]["pair_E"])
                if poly:
                    (a, b, _), y, mask = data[0].T, data[1], data[2]
                    torch.testing.assert_close(y, (a*a + a*b + b) % 7)
                    self.assertTrue(torch.equal(mask, g.tasks.modular(7, "add", 0, 0.6)[1]))
                else:
                    rows = cached_trajectory(out, folder / "cache.pt", [1], "cpu", baseline=base)
                    self.assertEqual([r["step"] for r in rows], [0, 1, 2])

    def test_even_spectrum_and_module_modes(self):
        for p in (6, 8):
            run = g.modular(p=p, width=8, device="cpu", steps=0, plot=False)
            model = run.model.train()
            model.blocks[0].attn.eval()
            grid, mask = g.tasks.modular(p, "add", 0, 0.3)
            result = analyze_model(model, grid.tokens, grid.targets, mask)
            self.assertTrue(model.training)
            self.assertFalse(model.blocks[0].attn.training)
            coeff = g.basis(p) @ model.embed.W_E[:, :p].double().T
            expected = torch.stack([x.square().sum() for x in coeff[1:].split(2)])
            torch.testing.assert_close(result["we_f"], expected)

    def test_cache_keys_and_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cache = folder / "trajectory.pt"
            g.modular(p=7, width=8, device="cpu", steps=1, output=folder, checkpoint_every=1, plot=False)
            for keys in ([1], [2], [2]):
                rows = cached_trajectory(folder, cache, keys, "cpu")
                self.assertEqual([r["key_freqs"] for r in rows], [keys, keys])
            g.resume(folder / "run.pt", 1, output=folder, checkpoint_every=1, plot=False, device="cpu")
            rows = cached_trajectory(folder, cache, [2], "cpu")
            self.assertEqual([r["step"] for r in rows], [0, 1, 2])

    def test_reject_incompatible_settings(self):
        from grokking.experiments import load_modular_run

        with tempfile.TemporaryDirectory() as tmp:
            base, out = Path(tmp) / "base", Path(tmp) / "out"
            opts = dict(device="cpu", steps=1, every=1, checkpoint_every=1)
            ref = g.modular(p=7, width=8, output=base, plot=False, **opts)
            with self.assertRaisesRegex(ValueError, "random_state"):
                load_modular_run(base, random_state=10, **opts)
            run, _, _ = train_from_baseline(base, out, fraction=0.3, **opts)
            self.assertNotEqual(run.run_id, ref.run_id)
            for change in (dict(fraction=0.6), dict(steps=2), dict(every=0), dict(checkpoint_every=0)):
                with self.assertRaises(ValueError):
                    train_from_baseline(base, out, **{**opts, "fraction": 0.3, **change})

    def test_logit_lens_layers(self):
        from grokking.analysis import logit_lens_rows

        with tempfile.TemporaryDirectory() as tmp:
            run = g.modular(p=7, layers=3, width=8, device="cpu", steps=1, plot=False,
                            checkpoint_every=1, output=tmp)
            grid, mask = g.tasks.modular(7, "add", 0, 0.3)
            lens = analyze_model(run.model, grid.tokens, grid.targets, mask, layerwise=True)["lens"]
            rows = logit_lens_rows(tmp, grid.tokens[~mask], grid.targets[~mask], "cpu")
            for i, metrics in enumerate(lens):
                self.assertAlmostEqual(rows[-1][f"L{i}_test_loss"], metrics["test_loss"], places=5)

    def test_project_term_and_animation_frames(self):
        from grokking.analysis import project_term
        from grokking.plots import animate_lines, scatter

        b = g.basis(7)
        term = torch.outer(b[1], b[2]).flatten()
        other = torch.outer(b[3], b[4]).flatten()
        torch.testing.assert_close(project_term(term + other, 1, 2, b), term)
        ys = [[2, 1, 3], [3, 2, 1]]
        for fig in (scatter([1, 2, 3], ys, show=False), animate_lines(ys, show=False)):
            self.assertEqual(len(fig.frames), 2)
            self.assertEqual(len(fig.layout.sliders[0].steps), 2)
            self.assertEqual(list(fig.frames[1].data[0].y), ys[1])

    def test_poly_warmup(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            out = Path(tmp) / "poly"
            g.modular(p=7, width=8, layers=2, device="cpu", steps=0,
                      output=base, checkpoint_every=1, plot=False)
            options = dict(steps=4, every=1, checkpoint_every=2, fraction=0.6,
                           device="cpu", show_progress=False)
            rates = []
            original = torch.optim.AdamW.step

            def record(opt, *args, **kwargs):
                rates.append(opt.param_groups[0]["lr"])
                return original(opt, *args, **kwargs)

            with patch.object(torch.optim.AdamW, "step", record):
                run, _, _ = train_from_baseline(base, out, warmup=2, **options)
            self.assertEqual(rates, [0.0005, 0.001, 0.001, 0.001])
            self.assertEqual(run.config["warmup"], 2)
            with self.assertRaisesRegex(ValueError, "warmup"):
                train_from_baseline(base, out, warmup=0, **options)
            restored, _, status = train_from_baseline(base, out, warmup=2, **options)
            self.assertEqual(status, "loaded")
            self.assertEqual(restored.history, run.history)

    def test_polynomial_spectral_diagnostics(self):
        from grokking.analysis import _pair_spectrum, polynomial_trajectory, scores
        from grokking.plots import polynomial_progress

        with tempfile.TemporaryDirectory() as tmp:
            base, out = Path(tmp) / "base", Path(tmp) / "poly"
            g.modular(p=7, width=8, layers=2, device="cpu", steps=0,
                      output=base, checkpoint_every=1, plot=False)
            run, data, _ = train_from_baseline(
                base, out, device="cpu", steps=2, every=1, checkpoint_every=1,
                fraction=0.6, warmup=1, show_progress=False,
            )
            rows = polynomial_trajectory(run, data, out, show_progress=False)
            self.assertEqual(rows, polynomial_trajectory(run, data, out, show_progress=False))
            self.assertEqual([r["step"] for r in rows], [0, 1, 2])
            self.assertGreaterEqual(rows[-1]["eta_final"], 0.85)
            tokens, targets, train = data
            logits = run.model(tokens)[:, -1, :7].detach().double()
            _, _, energy = _pair_spectrum(logits)
            result = analyze_model(run.model, *data)
            torch.testing.assert_close(energy, result["pair_E"].flatten())
            self.assertEqual(rows[-1]["K_2d_85"], result["K_2d_pairs_85"])
            self.assertAlmostEqual(rows[-1]["test_loss"], scores(logits[~train], targets[~train])[0])
            fig = polynomial_progress(run.history, rows, title="Test", warmup=1, show=False)
            self.assertGreaterEqual(len(fig.data), 10)

    def test_poly_cosine_after_warmup(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, out = Path(tmp) / "base", Path(tmp) / "poly"
            g.modular(p=7, width=8, layers=2, device="cpu", steps=0,
                      output=base, checkpoint_every=1, plot=False)
            options = dict(steps=10, every=1, checkpoint_every=5, fraction=0.6,
                           device="cpu", show_progress=False, warmup=2)
            run, _, _ = train_from_baseline(base, out, **options, cosine_decay=True)
            rates = [row["lr"] for row in run.history]
            self.assertEqual(rates[:3], [0.0, 0.0005, 0.001])
            self.assertAlmostEqual(rates[6], 0.000505)
            self.assertEqual(rates[-1], 1e-5)
            self.assertTrue(all(a > b for a, b in zip(rates[2:], rates[3:])))
            for change in ({}, {"cosine_decay": True, "min_lr": 1e-6}):
                with self.assertRaises(ValueError):
                    train_from_baseline(base, out, **options, **change)

    def test_layernorm_pairs(self):
        from grokking.experiments import layernorm_run

        with tempfile.TemporaryDirectory() as tmp:
            for task, fraction in (("add", 0.3), ("asym_poly", 0.8)):
                for depth in (1, 2):
                    initial, masks = [], []
                    for norm in (False, True):
                        opts = dict(
                            operation=task, fraction=fraction, layers=depth, norm=norm, random_state=42,
                            device="cpu", p=7, width=8, steps=3, every=2, checkpoint_every=2,
                            show_progress=False,
                        )
                        run, data, folder = layernorm_run(tmp, **opts)
                        masks.append(data[2])
                        self.assertEqual(len(run.model.blocks), depth)
                        for block in run.model.blocks:
                            for ln in (block.ln1, block.ln2):
                                self.assertIsInstance(ln, torch.nn.LayerNorm if norm else torch.nn.Identity)
                        self.assertIsNone(run.history[0]["grad_norm"])
                        self.assertEqual([r["step"] for r in run.history], [0, 2, 3])
                        for row in run.history[1:]:
                            self.assertGreater(row["grad_norm"], 0)
                        saved = torch.load(sorted(folder.glob("step_*.pt"))[0], weights_only=True,
                                           map_location="cpu")
                        initial.append(saved["model" if task == "add" else "state_dict"])
                        reloaded, _, _ = layernorm_run(tmp, **opts)
                        self.assertEqual(reloaded.history, run.history)
                    torch.testing.assert_close(masks[0], masks[1])
                    for name, value in initial[0].items():
                        torch.testing.assert_close(value, initial[1][name], rtol=0, atol=0)

    def test_add_cosine_and_resume(self):
        from grokking.experiments import load_modular_run

        with tempfile.TemporaryDirectory() as tmp:
            opts = dict(p=7, width=8, random_state=42, steps=10, warmup=2,
                        every=1, checkpoint_every=2, device="cpu", plot=False,
                        cosine_decay=True, min_lr=1e-5)
            run = g.modular(output=tmp, show_progress=False, **opts)
            rates = [row["lr"] for row in run.history]
            self.assertEqual(rates[:3], [0, 0.0005, 0.001])
            self.assertAlmostEqual(rates[6], 0.000505)
            self.assertEqual(rates[-1], 1e-5)
            self.assertEqual(load_modular_run(tmp, **opts).history, run.history)
            with self.assertRaisesRegex(ValueError, "cosine_decay"):
                load_modular_run(tmp, **dict(opts, cosine_decay=False))
            def save_partial(snapshot, row):
                if snapshot.step == 4:
                    snapshot.save(Path(tmp) / "partial.pt")

            g.modular(callback=save_partial, show_progress=False, **dict(opts, checkpoint_every=None))
            resumed = g.resume(Path(tmp) / "partial.pt", 6, device="cpu", plot=False,
                               show_progress=False)
            self.assertEqual(resumed.history, run.history)
