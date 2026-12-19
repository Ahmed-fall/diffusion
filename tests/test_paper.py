"""Unit tests for the diffRes paper pipeline (runnable via unittest or pytest)."""
from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from paper import benchmark, common, grid, pools, splits, stats


class TestCommonAndConfigs(unittest.TestCase):
    def test_resolve_repo_path_relocates_foreign_prefix(self):
        foreign = "/scratch/other_user/diffRes/data/manifests/ccic_master_manifest.csv"
        resolved = common.resolve_repo_path(foreign)
        self.assertEqual(Path(resolved), (common.ROOT / "data/manifests/ccic_master_manifest.csv").resolve())

    def test_resolve_repo_path_empty_and_nan(self):
        self.assertEqual(common.resolve_repo_path(""), "")
        self.assertEqual(common.resolve_repo_path(None), "")
        self.assertEqual(common.resolve_repo_path(float("nan")), "")

    def test_scout_config_invariants(self):
        cfg = common.load_config(common.ROOT / "configs/paper/scout.yaml")
        self.assertEqual(cfg["splits"]["replicates"], 1)
        self.assertEqual(cfg["splits"]["n_levels"], [10, 25, 50])
        self.assertNotEqual(cfg["splits"]["seed"], 2026)  # disjoint from full.yaml
        self.assertEqual(cfg["seg"]["primary_eval"], "val_holdout")
        arms = grid.phase_arms(cfg, "scout")
        names = [a["arm"] for a in arms]
        self.assertEqual(
            names,
            ["real_strong", "bgneg_strong", "cutpaste_strong", "ours_strong", "ours_relabel_strong", "sd_strong"],
        )
        for a in arms:
            if a["pool"]:
                pd_ = grid.pool_def(cfg, a["pool"])
                self.assertAlmostEqual(pd_["bg_ccic_frac"], 0.5, places=6)

        fcfg = common.load_config(common.ROOT / "configs/paper/full.yaml")
        self.assertAlmostEqual(grid.pool_def(fcfg, "ours")["bg_ccic_frac"], 0.5, places=6)
        p3_arms = [a["arm"] for a in grid.phase_arms(fcfg, "3")]
        self.assertIn("sd_relabel_strong", p3_arms)
        self.assertIn("ours_relabel_strong", p3_arms)

    def test_amp_and_gpu_helpers(self):
        import os
        import torch
        dt = common.amp_dtype()
        self.assertIn(dt, (torch.bfloat16, torch.float16))
        sc = common.make_grad_scaler(dt)
        self.assertEqual(sc.is_enabled(), (dt == torch.float16) and torch.cuda.is_available())
        old = os.environ.get("PAPER_GPUS")
        try:
            os.environ["PAPER_GPUS"] = "0,1"
            self.assertEqual(common.visible_gpus(), ["0", "1"])
        finally:
            if old is None:
                os.environ.pop("PAPER_GPUS", None)
            else:
                os.environ["PAPER_GPUS"] = old
        old_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = "1"
            self.assertEqual(common.PowerMeter().gpu, 1)
        finally:
            if old_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_cvd

    def test_full_and_smoke_plan_no_error(self):
        for rel in ("configs/paper/full.yaml", "configs/paper/scout.yaml",
                    "configs/paper/core_edge.yaml", "configs/paper/iad.yaml"):
            cfg = common.load_config(common.ROOT / rel)
            with tempfile.TemporaryDirectory() as td:
                cfg["work_dir"] = td
                out = benchmark.plan(cfg)
                self.assertIn("phases", out)
                self.assertTrue((Path(td) / "plan.json").exists())


class TestPools(unittest.TestCase):
    def test_stratified_bg_sampling_exact_ratio_across_n(self):
        for n_c5 in (8, 20, 50):
            bg_df = pd.DataFrame(
                [{"source": "ccic_negative"} for _ in range(50)]
                + [{"source": "crack500_nocrack"} for _ in range(n_c5)]
            )
            rng = np.random.default_rng(123)
            idx, frac = pools.sample_bg_indices(bg_df, 500, rng, ccic_frac=0.5)
            self.assertEqual(len(idx), 500)
            self.assertAlmostEqual(frac, 0.5, places=6)
            ccic_count = int((bg_df["source"].to_numpy()[idx] == "ccic_negative").sum())
            self.assertEqual(ccic_count, 250)

    def test_resolve_indices_modes(self):
        m = 20
        z = {
            "imgs": np.zeros((m, 4, 4, 3), np.uint8),
            "lapvar": np.linspace(1.0, 30.0, m, dtype=np.float32),
            "align_iou": np.linspace(0.1, 0.9, m, dtype=np.float32),
        }
        idx_first = pools.resolve_indices({"select": "first", "n": 5}, z)
        self.assertEqual(idx_first.tolist(), [0, 1, 2, 3, 4])

        idx_lv = pools.resolve_indices({"select": "lapvar_band", "n": 20}, z)
        self.assertTrue(np.all((z["lapvar"][idx_lv] >= pools.TAU_BLUR) & (z["lapvar"][idx_lv] <= pools.TAU_UPPER)))

        idx_al = pools.resolve_indices({"select": "align_drop", "drop_frac": 0.3, "n": 20}, z)
        self.assertEqual(len(idx_al), 14)
        self.assertTrue(np.all(z["align_iou"][idx_al] > np.quantile(z["align_iou"], 0.3)))

        with tempfile.TemporaryDirectory() as td:
            sfp = Path(td) / "scores.npy"
            sc = np.arange(m, dtype=np.float32)
            np.save(sfp, sc)
            idx_u = pools.resolve_indices({"select": "utility_drop", "score_file": str(sfp), "drop_frac": 0.25, "n": 10}, z)
            self.assertEqual(len(idx_u), 10)
            self.assertTrue(np.all(sc[idx_u] > np.quantile(sc, 0.25)))

    def test_relabel_from_pixels_detects_dark_crack(self):
        bg = np.full((64, 64, 3), 200, np.uint8)
        gen = bg.copy()
        hole = np.zeros((64, 64), np.float32)
        hole[16:48, 20:44] = 1.0
        gen[20:44, 30:35] = 70  # clear dark crack stripe inside hole
        rl, soft = pools.relabel_from_pixels(gen, bg, hole)
        self.assertGreater(rl[20:44, 30:35].mean(), 0.7)
        self.assertEqual(int(rl[hole < 0.5].sum()), 0)
        self.assertEqual(int(soft[hole < 0.5].sum()), 0)


class TestStats(unittest.TestCase):
    def test_holm_correction(self):
        adj = stats.holm([0.01, 0.04, 0.03, 0.20])
        np.testing.assert_allclose(adj, [0.04, 0.09, 0.09, 0.20], atol=1e-9)

    def test_best_control_uses_val_dice_not_test(self):
        df = pd.DataFrame([
            dict(arm="ctrl_a", n=50, model="m", val_dice=0.80, **{"crack500_test.dice": 0.60}),
            dict(arm="ctrl_b", n=50, model="m", val_dice=0.70, **{"crack500_test.dice": 0.90}),
        ])
        self.assertEqual(stats.best_control(df, ["ctrl_a", "ctrl_b"], 50, "m"), "ctrl_a")

    def test_compare_superiority_and_tost(self):
        rows = []
        for r in range(5):
            for s in range(3):
                b_val = 0.68 + 0.005 * r + 0.001 * s
                rows.append(dict(arm="real_strong", rep=r, n=50, model="m", seed=s, val_dice=b_val, **{"crack500_test.dice": b_val}))
                rows.append(dict(arm="ours_strong", rep=r, n=50, model="m", seed=s, val_dice=b_val + 0.02, **{"crack500_test.dice": b_val + 0.02 + 0.0005 * (r - 2)}))
                rows.append(dict(arm="ours_lite", rep=r, n=50, model="m", seed=s, val_dice=b_val + 0.02, **{"crack500_test.dice": b_val + 0.02 + 0.0002 * (r - 2)}))
        df = pd.DataFrame(rows)
        sup = stats.compare(df, dict(name="H1", family="primary", a="ours_strong", b="real_strong"), B=500)
        self.assertEqual(len(sup), 1)
        self.assertGreater(sup[0]["delta"], 0.015)
        self.assertLess(sup[0]["p"], 0.01)

        eq = stats.compare(df, dict(name="E1", family="eq", type="equivalence", margin=0.005, a="ours_lite", b="ours_strong"), B=500)
        self.assertEqual(len(eq), 1)
        self.assertLess(eq[0]["p_tost"], 0.05)

    def test_gate_max_n_and_fnmatch(self):
        cfg = {
            "seg": {"primary_eval": "crack500_test"},
            "phases": {"1": {"gate": {"name": "G1", "comparisons": ["H1_*", "H2_*"], "min_delta": 0.01, "alpha": 0.05, "max_n": 50}}},
        }
        res_fail = pd.DataFrame([
            dict(comparison="H1_c5", b="real_strong", n=100, model="m", metric="crack500_test.dice", delta=0.02, p_holm=0.01),
            dict(comparison="S1_sec", b="real_strong", n=25, model="m", metric="crack500_test.dice", delta=0.02, p_holm=0.01),
        ])
        self.assertEqual(stats.evaluate_gate(cfg, "1", res_fail)["verdict"], "NOT MET")

        res_pass = pd.DataFrame([
            dict(comparison="H1_c5", b="real_strong", n=25, model="m", metric="crack500_test.dice", delta=0.015, p_holm=0.02),
        ])
        self.assertEqual(stats.evaluate_gate(cfg, "1", res_pass)["verdict"], "PASS")


class TestSplitsDisjointness(unittest.TestCase):
    def test_scout_splits_and_val_holdout(self):
        if not (common.CRACK500 / "train/images").exists():
            self.skipTest("CRACK500 not present")
        with tempfile.TemporaryDirectory() as td:
            cfg = common.load_config(common.ROOT / "configs/paper/scout.yaml")
            cfg["manifests_dir"] = str(Path(td) / "manifests")
            cfg["work_dir"] = str(Path(td) / "work")
            summary = splits.build(cfg)
            self.assertGreater(summary["val_holdout"], 100)
            md = Path(cfg["manifests_dir"])
            test = pd.read_csv(md / "test.csv")
            tr10 = pd.read_csv(md / "rep0/train_N10.csv")
            tr25 = pd.read_csv(md / "rep0/train_N25.csv")
            tr50 = pd.read_csv(md / "rep0/train_N50.csv")
            val = pd.read_csv(md / "rep0/val.csv")
            vh = pd.read_csv(md / "val_holdout.csv")
            self.assertTrue(set(tr10["filepath"]) < set(tr25["filepath"]) < set(tr50["filepath"]))
            self.assertFalse(set(tr50["parent"]) & set(test["parent"]))
            self.assertFalse(set(val["parent"]) & set(test["parent"]))
            self.assertFalse(set(vh["parent"]) & set(test["parent"]))
            self.assertFalse(set(vh["parent"]) & set(val["parent"]))
            self.assertFalse(set(vh["parent"]) & set(tr50["parent"]))


class TestBootstrapExtractors(unittest.TestCase):
    def test_unpack_ccic_and_extract_crack500(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("setup_ws", str(common.ROOT / "scripts/setup_workstation.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Synthetic CCIC zips matching HF mohammadnajeeb/concrete_crack_images layout
            z_tr = td / "train.zip"
            z_te = td / "test.zip"
            with zipfile.ZipFile(z_tr, "w") as z:
                z.writestr("train/Negative/00001.jpg", b"img1")
                z.writestr("train/Positive/00002.jpg", b"img2")
            with zipfile.ZipFile(z_te, "w") as z:
                z.writestr("test/Negative/00003.jpg", b"img3")
                z.writestr("test/Positive/00004.jpg", b"img4")
            n_neg, n_pos = mod.unpack_ccic_zips([z_tr, z_te], td / "ccic")
            self.assertEqual((n_neg, n_pos), (2, 2))
            self.assertTrue((td / "ccic/Negative/00001.jpg").exists())
            self.assertTrue((td / "ccic/Positive/00004.jpg").exists())

            # Synthetic FPHBN CRACK500 crop zips
            c5_src = td / "fphbn/CRACK500"
            c5_src.mkdir(parents=True)
            for sp in ("train", "val", "test"):
                with zipfile.ZipFile(c5_src / f"{sp}crop.zip", "w") as z:
                    z.writestr(f"{sp}crop/20160303_093537_1_1.jpg", b"jpg")
                    z.writestr(f"{sp}crop/20160303_093537_1_1.png", b"png")
            counts = mod.extract_crack500_from_fphbn(td / "fphbn", td / "crack500")
            self.assertEqual(counts, {"train": 1, "val": 1, "test": 1})
            self.assertTrue((td / "crack500/train/images/20160303_093537_1_1.jpg").exists())
            self.assertTrue((td / "crack500/test/masks/20160303_093537_1_1.png").exists())


class TestCoreEdgePhotometric(unittest.TestCase):
    def test_photometric_cf_cancels_decoder_bias_and_suppresses_halo(self):
        from scipy.ndimage import distance_transform_edt
        from paper.core_edge_adapt import photometric_cf_sample

        bg = np.full((64, 64, 3), 180, np.uint8)
        # Simulate decoder bias (+15 brightness shift in both bg_rt and gen) + dark crack on thin line + faint halo
        bg_rt = np.full((64, 64, 3), 195 / 255.0, np.float32)
        gen = bg_rt.copy()
        thin = np.zeros((64, 64), np.uint8)
        thin[16:48, 31:33] = 1
        hole = np.zeros((64, 64), np.float32)
        hole[12:52, 20:44] = 1.0
        gen[16:48, 22:42] -= 0.12  # wide halo darkening
        gen[16:48, 31:33] -= 0.45  # strong crack on thin trajectory
        dist = distance_transform_edt(~(thin > 0)).astype(np.float32)

        syn, soft, hard = photometric_cf_sample(bg, bg_rt, gen, hole, dist, sigma_d=3.0)
        # Outside hole must be bit-identical to native bg (zero seam, zero decoder bias)
        np.testing.assert_array_equal(syn[hole == 0], bg[hole == 0])
        # On thin crack, syn is darkened and soft label is high
        self.assertLess(syn[20:44, 31:33].mean(), 130.0)
        self.assertGreater(soft[20:44, 31:33].mean(), 180.0)
        # Far out in the dilated halo (dist >= 9 px), spatial taper strongly suppresses soft label
        self.assertLess(soft[20:44, 22].mean(), 20.0)
        self.assertEqual(int(hard[20:44, 22].sum()), 0)

        # Untapered ablation preserves halo darkening while tapered soft_cf suppresses it
        _, soft_t, _, soft_un = pools.photometric_cf_sample(
            bg, bg_rt, gen, hole, dist, sigma_d=3.0, return_untapered=True
        )
        np.testing.assert_array_equal(soft_t, soft)
        self.assertGreater(soft_un[20:44, 22].mean(), soft_t[20:44, 22].mean() + 40.0)

    def test_core_edge_config_and_raw_pool_paths(self):
        from paper import run as prun

        cfg = common.load_config(common.ROOT / "configs/paper/core_edge.yaml")
        self.assertEqual(cfg["all_phases"], ["4"])
        d_rgb = grid.pool_def(cfg, "ours_lite")
        d_cf = grid.pool_def(cfg, "core_edge")
        d_cf_mask = grid.pool_def(cfg, "core_edge_mask")
        d_cf_un = grid.pool_def(cfg, "core_edge_untapered")
        d_cf_taesd = grid.pool_def(cfg, "core_edge_taesd")

        fp_rgb = prun.raw_student_fp(cfg, d_rgb, 0, 50)
        fp_cf = prun.raw_student_fp(cfg, d_cf, 0, 50)
        fp_cf_mask = prun.raw_student_fp(cfg, d_cf_mask, 0, 50)
        fp_cf_un = prun.raw_student_fp(cfg, d_cf_un, 0, 50)
        fp_cf_taesd = prun.raw_student_fp(cfg, d_cf_taesd, 0, 50)

        # Legacy RGB path stays unchanged; CoRe-Edge gets its own directory and shares raw .npz across label variants
        self.assertNotIn("photometric_cf", str(fp_rgb))
        self.assertIn("photometric_cf_s4", str(fp_cf))
        self.assertNotEqual(fp_rgb, fp_cf)
        self.assertEqual(fp_cf, fp_cf_mask)
        self.assertEqual(fp_cf, fp_cf_un)
        self.assertNotEqual(fp_cf, fp_cf_taesd)

        # Verify load_pool returns scale=255.0 for soft_cf and soft_untapered, and 1.0 for mask
        with tempfile.TemporaryDirectory() as td:
            raw_fp = Path(td) / "raw.npz"
            common.save_npz_atomic(
                raw_fp,
                imgs=np.zeros((4, 8, 8, 3), np.uint8),
                mask=np.ones((4, 8, 8), np.uint8),
                soft_cf=np.full((4, 8, 8), 128, np.uint8),
                soft_untapered=np.full((4, 8, 8), 200, np.uint8),
            )
            for lab, exp_scale in (("mask", 1.0), ("soft_cf", 255.0), ("soft_untapered", 255.0)):
                spec_fp = pools.write_spec(Path(td) / f"{lab}.pool.json", raw_fp, label=lab, n=3)
                xs, ys, scale = pools.load_pool(spec_fp)
                self.assertEqual(len(xs), 3)
                self.assertEqual(len(ys), 3)
                self.assertEqual(scale, exp_scale)


class TestBreakthroughIADAndVetoUDA(unittest.TestCase):
    def test_iad_student_forward_hole_support_and_noise_sensitivity(self):
        import torch
        from scipy.ndimage import distance_transform_edt
        from paper.iad_student import IADStudent, iad_render_and_label

        torch.manual_seed(0)
        net = IADStudent(chs=(16, 32, 48, 64), r_max=0.85).eval()
        n_params = sum(p.numel() for p in net.parameters())
        self.assertLess(n_params, 1_000_000)

        x = torch.rand(2, 6, 64, 64)
        hole = torch.zeros(2, 1, 64, 64)
        hole[:, :, 16:48, 20:44] = 1.0
        x[:, 5:6] = hole

        n1 = torch.randn(2, 4, 8, 8)
        n2 = torch.randn(2, 4, 8, 8)
        with torch.no_grad():
            r1 = net(x, n1)
            r2 = net(x, n2)
        self.assertEqual(tuple(r1.shape), (2, 1, 64, 64))
        self.assertTrue(torch.all((r1 >= 0.0) & (r1 <= 0.85)))
        # Strictly zero attenuation outside hole -> native background untouched
        self.assertEqual(float(r1[hole == 0].abs().max().item()), 0.0)
        # Distinct latent noise draws produce distinct crack attenuation profiles
        self.assertGreater(float((r1 - r2).abs().max().item()), 1e-4)

        bg = np.full((64, 64, 3), 200, np.uint8)
        rmap = np.zeros((64, 64), np.float32)
        rmap[16:48, 22:42] = 0.12
        rmap[16:48, 31:33] = 0.55
        thin = np.zeros((64, 64), np.uint8)
        thin[16:48, 31:33] = 1
        dist = distance_transform_edt(~(thin > 0)).astype(np.float32)
        syn, soft, hard = iad_render_and_label(bg, rmap, hole[0, 0].numpy(), dist, sigma_d=3.0)
        np.testing.assert_array_equal(syn[hole[0, 0].numpy() == 0], bg[hole[0, 0].numpy() == 0])
        self.assertLess(syn[20:44, 31:33].mean(), 120.0)
        self.assertGreater(soft[20:44, 31:33].mean(), 180.0)
        self.assertLess(soft[20:44, 22].mean(), 25.0)
        self.assertEqual(int(hard[20:44, 22].sum()), 0)

        # Coupled mode removes far-halo darkening from I_syn AND saturates crack core to 255
        syn_c, soft_c, hard_c = iad_render_and_label(bg, rmap, hole[0, 0].numpy(), dist, sigma_d=3.0, coupled=True)
        self.assertEqual(int(soft_c[20:44, 31:33].min()), 255)
        self.assertGreater(syn_c[20:44, 22].mean(), 196.0)
        self.assertEqual(int(soft_c[20:44, 22].max()), 0)
        self.assertEqual(int(hard_c[20:44, 22].sum()), 0)

        # Verify raw_iad_fp namespaces coupled=True separately from coupled=False
        from paper import run as prun
        cfg = common.load_config(common.ROOT / "configs/paper/iad.yaml")
        fp_v1 = prun.raw_iad_fp(cfg, grid.pool_def(cfg, "iad_v1"), 0, 50)
        fp_cpl = prun.raw_iad_fp(cfg, grid.pool_def(cfg, "iad_cpl"), 0, 50)
        self.assertNotEqual(fp_v1, fp_cpl)
        self.assertIn("_cpl1_", str(fp_cpl))

    def test_veto_masked_loss_zero_gradient_on_vetoed_pixels(self):
        import torch
        import torch.nn.functional as F
        from paper.breakthrough_probe import build_veto_supervision, masked_bce_dice_loss

        torch.manual_seed(7)
        logits = torch.randn(2, 1, 32, 32, requires_grad=True)
        yb = (torch.rand(2, 1, 32, 32) > 0.85).float()
        wb_ones = torch.ones_like(yb)

        # 1) All-ones weight matches standard BCE + per-image Dice identically
        loss_vm = masked_bce_dice_loss(logits, yb, wb_ones)
        p = torch.sigmoid(logits)
        inter = (p * yb).sum((1, 2, 3))
        ref_dice = 1.0 - ((2.0 * inter + 1.0) / (p.sum((1, 2, 3)) + yb.sum((1, 2, 3)) + 1.0)).mean()
        ref_loss = F.binary_cross_entropy_with_logits(logits, yb) + ref_dice
        self.assertAlmostEqual(float(loss_vm.item()), float(ref_loss.item()), places=5)

        # 2) Vetoed zone (wb == 0) receives identically 0.000000 gradient even with poisoned Y=0 labels
        logits2 = torch.randn(2, 1, 32, 32, requires_grad=True)
        wb = torch.ones_like(yb)
        wb[:, :, 8:20, 10:22] = 0.0
        yb_poison = yb.clone()
        yb_poison[:, :, 8:20, 10:22] = 0.0
        loss2 = masked_bce_dice_loss(logits2, yb_poison, wb)
        loss2.backward()
        self.assertEqual(float(logits2.grad[:, :, 8:20, 10:22].abs().max().item()), 0.0)
        self.assertGreater(float(logits2.grad[:, :, :6, :6].abs().max().item()), 0.0)

        # 3) build_veto_supervision vetoes suspected background cracks while keeping synthetic crack active
        soft_u8 = np.zeros((32, 32), np.uint8)
        soft_u8[4:28, 6:8] = 220  # synthetic crack
        hole = np.zeros((32, 32), np.float32)
        hole[2:30, 4:10] = 1.0
        p_src = np.zeros((32, 32), np.float32)
        p_src[10:24, 24:26] = 0.35  # pre-existing unlabelled target crack elsewhere in patch

        y_p, w_p = build_veto_supervision(soft_u8, hole, p_src, tau_veto=0.03, dilate_px=2, tau_pos=None)
        self.assertEqual(int(w_p[15, 7]), 255)   # synthetic crack supervised
        self.assertGreater(int(y_p[15, 7]), 200)
        self.assertEqual(int(w_p[15, 25]), 0)    # pre-existing real crack vetoed (not forced to 0!)
        self.assertEqual(int(w_p[2, 16]), 255)   # certified clean target background supervised as 0
        self.assertEqual(int(y_p[2, 16]), 0)

        y_h, w_h = build_veto_supervision(soft_u8, hole, np.where(p_src > 0, 0.90, 0.0),
                                          tau_veto=0.03, dilate_px=2, tau_pos=0.80)
        self.assertEqual(int(w_h[15, 25]), 255)  # high-confidence target crack anchored as positive
        self.assertEqual(int(y_h[15, 25]), 255)
        self.assertEqual(int(w_h[15, 23]), 0)    # uncertain boundary around it still vetoed!

        # Quantile floor prevents clean_area=0% collapse when ambient p_src exceeds tau_veto everywhere
        p_elevated = np.full((32, 32), 0.12, np.float32)
        p_elevated[10:24, 24:26] = 0.65
        _, w_safe = build_veto_supervision(soft_u8, hole, p_elevated, tau_veto=0.05, dilate_px=1, max_veto_quantile=0.90)
        self.assertGreater((w_safe > 0).mean(), 0.70)
        self.assertEqual(int(w_safe[15, 25]), 0)

    def test_vm_uda_eval_job_grid_and_report_pipeline(self):
        from paper import vm_uda_eval as vme

        cfg = common.load_config(common.ROOT / "configs/paper/iad.yaml")
        jobs = vme.build_jobs(cfg, reps=[0, 1, 2, 3, 4], n=50, seeds=[0, 1, 2, 3, 4],
                              models=["mobilenetv3_unet", "resnet18_unet"],
                              targets=vme.DEFAULT_TARGETS)
        # 4 source arms * 5*2*5 (200) + 7 target arms * 5 targets * 5*2*5 (1750) = 1950
        self.assertEqual(len(jobs), 1950)
        self.assertEqual(len({j["name"] for j in jobs}), 1950)

        # Verify confidence-filtered pseudo & vetoed negonly supervision masks
        p_batch = np.zeros((2, 32, 32), np.float32)
        p_batch[:, 8:24, 15:17] = 0.90   # high-confidence crack
        p_batch[:, 8:24, 13:15] = 0.45   # uncertain crack edge
        yc, wc = vme.build_pseudo_conf_arrays(p_batch, tau_veto=0.20, dilate_px=1, tau_pos=0.80)
        self.assertEqual(int(yc[0, 16, 16]), 255)
        self.assertEqual(int(wc[0, 16, 16]), 255)  # high-conf positive active
        self.assertEqual(int(wc[0, 16, 14]), 0)    # uncertain band ignore-masked
        self.assertEqual(int(yc[0, 2, 2]), 0)
        self.assertEqual(int(wc[0, 2, 2]), 255)    # certified clean background active

        with tempfile.TemporaryDirectory() as td:
            neg_fp = Path(td) / "neg.npz"
            bgs = np.full((2, 32, 32, 3), 120, np.uint8)
            vme.build_vm_negonly_pool(bgs, p_batch, neg_fp, tau_veto=0.20, dilate_px=1)
            zn = np.load(neg_fp)
            self.assertEqual(int(zn["y_pure"].max()), 0)     # zero injected cracks
            self.assertEqual(int(zn["w_pure"][0, 16, 16]), 0)  # suspected crack vetoed
            self.assertEqual(int(zn["w_pure"][0, 2, 2]), 255)  # clean target surface active

        # Synthetic 5-rep report test verifying Holm + paired comparisons + Markdown output
        with tempfile.TemporaryDirectory() as td:
            cfg["work_dir"] = td
            root = vme.vm_root(cfg)
            for rep in range(5):
                for seed in range(2):
                    for arm, tgt, f1, c5 in [
                        ("source_core_edge_ccicenc", "all", 0.55 + 0.01 * rep, 0.67),
                        ("source_iad_cpl_ccicenc", "all", 0.58 + 0.01 * rep, 0.67),
                        ("target_pseudo", "cfd", 0.54 + 0.01 * rep, 0.65),
                        ("target_unvetoed", "cfd", 0.25 + 0.01 * rep, 0.64),
                        ("target_vm_core_edge", "cfd", 0.68 + 0.01 * rep, 0.675),
                        ("target_vm_iad", "cfd", 0.65 + 0.01 * rep, 0.672),
                    ]:
                        j = dict(kind=("source" if tgt == "all" else "target"), arm=arm, target=tgt,
                                 rep=rep, n=50, model="mobilenetv3_unet", seed=seed,
                                 name=f"{arm}__{tgt}__rep{rep}__N50__mobilenetv3_unet__s{seed}")
                        common.write_json(vme.job_result_fp(root, j), dict(
                            meta=j, val_dice=0.75,
                            test={"crack500_test": {"dice": c5}, "cfd": {"f1_tol2": f1, "dice": f1}},
                        ))
            rep_fp = vme.stage_report(cfg, targets=["cfd"], n=50, B=200)
            self.assertTrue(rep_fp.exists())
            cmp_df = pd.read_csv(root / "comparisons.csv")
            v3 = cmp_df[cmp_df["comparison"] == "V3_vm_core_vs_unvetoed_cfd"].iloc[0]
            self.assertGreater(v3["delta"], 0.40)
            self.assertEqual(int(v3["n_reps"]), 5)
            self.assertEqual(int(v3["wins"]), 10)


class TestHeldoutSeal(unittest.TestCase):
    def test_sealed_until_freeze_and_dhash_is_64bit(self):
        from PIL import Image
        from paper import heldout

        img = Image.fromarray((np.random.default_rng(0).random((64, 64)) * 255).astype(np.uint8))
        self.assertLess(heldout._dhash(img), 2 ** 64)
        old = heldout.FREEZE
        try:
            with tempfile.TemporaryDirectory() as td:
                heldout.FREEZE = Path(td) / "freeze.json"
                with self.assertRaises(PermissionError):
                    heldout.load_sealed({"work_dir": td}, "crkwh100")
        finally:
            heldout.FREEZE = old


class TestSealedConfirmation(unittest.TestCase):
    def test_group_split_is_deterministic_and_leak_free(self):
        from paper.vm_uda_eval import sealed_group_split
        rows = [dict(key=f"{s:04d}-{v}", group=f"{s:04d}") for s in range(40) for v in range(1, s % 4 + 2)]
        a1, t1 = sealed_group_split(rows, 2028)
        a2, t2 = sealed_group_split(rows, 2028)
        self.assertEqual((a1, t1), (a2, t2))
        self.assertEqual(sorted(a1 + t1), list(range(len(rows))))
        self.assertFalse({rows[i]["group"] for i in a1} & {rows[i]["group"] for i in t1})

    def test_scores_sealed_roi_and_tolerance_ap(self):
        import torch
        from paper.seg import scores_sealed
        Y = torch.zeros((2, 32, 32), dtype=torch.uint8)
        Y[:, 4:20, 5] = 1                      # 1-px crack inside the ROI
        roi = torch.zeros_like(Y)
        roi[:, :, :16] = 1
        P = torch.full((2, 32, 32), 0.05)
        P[:, 4:20, 6] = 0.9                    # prediction 1 px off the skeleton
        P[:, :, 20:] = 0.99                    # confident garbage outside the ROI
        sc = scores_sealed(P, Y, 0.5, roi=roi)
        self.assertAlmostEqual(sc["f1_tol2"], 1.0, places=6)
        self.assertGreater(sc["ap_tol2"], 0.99)  # tolerance AP forgives the 1-px offset
        self.assertLess(sc["ap_full"], 0.2)      # pixel-exact AP does not
        # monotone recalibration (power transform) barely moves tolerance AP
        sc2 = scores_sealed(P ** 3, Y, 0.5, roi=roi)
        self.assertAlmostEqual(sc["ap_tol2"], sc2["ap_tol2"], places=2)

    def test_fixed_sequence_gating_and_guard(self):
        import pandas as pd
        from paper.confirm import fixed_sequence
        fz = dict(grid=dict(replicates=12), primary=dict(
            arm="A", alpha=0.05, models=["m1", "m2"], guard=dict(metric="ap_tol2", min_delta=0.0)))
        rng = np.random.default_rng(0)
        rows_f, rows_g = [], []
        effects = {"B1": (0.05, 0.01), "B2": (0.05, -0.01), "B3": (0.05, 0.01)}  # B2 fails the AP guard
        for rep in range(12):
            for model in ["m1", "m2"]:
                for seed in range(3):
                    base = rng.normal(0.5, 0.02)
                    rows_f.append(dict(arm="A", rep=rep, model=model, seed=seed, f1_tol2=base))
                    rows_g.append(dict(arm="A", rep=rep, model=model, seed=seed, ap_tol2=0.3))
                    for b, (df1, dap) in effects.items():
                        rows_f.append(dict(arm=b, rep=rep, model=model, seed=seed,
                                           f1_tol2=base - df1 + rng.normal(0, 0.005)))
                        rows_g.append(dict(arm=b, rep=rep, model=model, seed=seed, ap_tol2=0.3 - dap))
        tiers = [dict(name="T1", vs="B1"), dict(name="T2", vs="B2"), dict(name="T3", vs="B3")]
        out = fixed_sequence(tiers, pd.DataFrame(rows_f), pd.DataFrame(rows_g), fz)
        self.assertEqual([r["confirmed"] for r in out], [True, False, False])
        self.assertFalse(out[1]["guard_ok"])
        self.assertFalse(out[2]["tested"])     # gate closed after T2, even though T3 would pass

    def test_freeze_matches_config_and_code(self):
        from paper import vm_uda_eval
        fz = common.read_json(common.ROOT / "records" / "freeze.json")
        cfg = common.load_config(common.ROOT / "configs/paper/confirm.yaml")
        self.assertEqual(int(fz["grid"]["replicates"]), int(cfg["splits"]["replicates"]))
        self.assertEqual(fz["targets"], ["crkwh100", "crackls315", "stone331"])
        known = {a for a, *_ in vm_uda_eval.SOURCE_ARMS} | {a for a, *_ in vm_uda_eval.TARGET_ARMS}
        self.assertTrue(set(fz["arms"]["source"] + fz["arms"]["target"]) <= known)
        used = {fz["primary"]["arm"]} | {t["vs"] for t in fz["primary"]["tiers"]} | {x for p in fz["secondary_pairs"] for x in p}
        self.assertTrue(used <= set(fz["arms"]["source"] + fz["arms"]["target"]))
        self.assertEqual(fz["data"]["mask_key"], "masks_any")

        # Verify load_sealed() actually resolves nested freeze["data"]["mask_key"] == "masks_any"
        from paper import heldout
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "cache" / "heldout_sealed"
            cdir.mkdir(parents=True, exist_ok=True)
            common.save_npz_atomic(
                cdir / "crkwh100.npz",
                imgs=np.zeros((2, 8, 8, 3), np.uint8),
                masks=np.zeros((2, 8, 8), np.uint8),
                masks_any=np.ones((2, 8, 8), np.uint8),
                roi=np.ones((2, 8, 8), np.uint8),
                names=np.array(["a", "b"]),
            )
            _, loaded_m, _ = heldout.load_sealed({"work_dir": td}, "crkwh100")
            self.assertEqual(int(loaded_m.sum()), 2 * 8 * 8)


class TestExploreDACSOracle(unittest.TestCase):
    """Post-freeze exploratory references (paper/explore.py)."""

    def test_classmix_and_mix_weights(self):
        import torch
        from paper import explore
        ys = torch.zeros(2, 1, 8, 8); ys[:, :, 3, :] = 1
        m = explore.classmix_mask(ys, "fg")
        self.assertTrue(torch.equal(m, ys))
        g = torch.Generator().manual_seed(0)
        mr = explore.classmix_mask(ys, "random", g)
        for i in range(2):  # each image takes either exactly the crack pixels or exactly the background
            self.assertTrue(torch.equal(mr[i], ys[i]) or torch.equal(mr[i], 1 - ys[i]))
        xs, xt = torch.ones(2, 3, 8, 8), torch.zeros(2, 3, 8, 8)
        yt = torch.zeros(2, 1, 8, 8); yt[:, :, 6, 6] = 1
        roi = torch.ones(2, 1, 8, 8); roi[:, :, :, 0] = 0
        q = torch.tensor([0.25, 0.75])
        x, y, w = explore.dacs_mix(xs, ys, xt, yt, roi, q, m)
        self.assertTrue(torch.equal(x[:, :1], m))                    # source pixels pasted only under the mask
        self.assertEqual(float(y[0, 0, 3, 2]), 1.0)                  # source label kept
        self.assertEqual(float(y[0, 0, 6, 6]), 1.0)                  # target pseudo-label kept
        self.assertEqual(float(w[0, 0, 3, 0]), 1.0)                  # source pixel: weight 1 even off target ROI
        self.assertAlmostEqual(float(w[1, 0, 5, 5]), 0.75)           # target pixel: weight q
        self.assertEqual(float(w[0, 0, 5, 0]), 0.0)                  # target pixel off ROI: no loss

    def test_confidence_weight_and_ema(self):
        import torch
        from paper import explore
        p = torch.full((1, 1, 4, 4), 0.99); p[0, 0, 0, :] = 0.6
        roi = torch.ones(1, 1, 4, 4)
        self.assertAlmostEqual(float(explore.confidence_weight(p, roi)), 12 / 16)
        roi[0, 0, 0, :] = 0  # unconfident row off the ROI is not counted
        self.assertAlmostEqual(float(explore.confidence_weight(p, roi)), 1.0)
        # DACS mixed loss: an exact prediction costs ~0 whatever q is, and q scales the loss of a
        # target-only image (it must not cancel out of either term)
        yb = torch.zeros(1, 1, 8, 8); yb[:, :, 2:6, 2:6] = 1.0
        lg_exact = torch.where(yb > 0.5, torch.full_like(yb, 10.0), torch.full_like(yb, -10.0))
        q4 = torch.tensor([0.4])
        self.assertLess(float(explore.dacs_mixed_loss(lg_exact, yb, torch.full_like(yb, 0.4), q4)), 0.01)
        lg_bad = torch.zeros_like(yb)
        l_full = float(explore.dacs_mixed_loss(lg_bad, yb, torch.ones_like(yb), torch.tensor([1.0])))
        l_q = float(explore.dacs_mixed_loss(lg_bad, yb, torch.full_like(yb, 0.25), torch.tensor([0.25])))
        self.assertAlmostEqual(l_q, 0.25 * l_full, places=5)
        s, t = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        explore.ema_update(t, s, it=0)  # first step copies the student (alpha_0 = 0)
        self.assertTrue(torch.allclose(t.weight, s.weight))
        old = t.weight.clone()
        with torch.no_grad():
            s.weight.add_(1.0)
        explore.ema_update(t, s, it=1000)  # alpha capped at 0.99
        self.assertTrue(torch.allclose(t.weight, 0.99 * old + 0.01 * s.weight))

    def test_jobs_split_and_gap(self):
        from paper import explore
        fz = json.load(open(common.ROOT / "records" / "freeze.json"))
        jobs = explore.build_jobs(fz, 50)
        self.assertEqual(sum(j["kind"] == "dacs" for j in jobs), 12 * 3 * 2 * 5)
        self.assertEqual(sum(j["kind"] == "oracle" for j in jobs), 3 * 2 * 5)
        self.assertEqual(len({(j["arm"], j["name"]) for j in jobs}), len(jobs))
        rows = [dict(key=f"s{i // 3}-{i % 3}", group=f"s{i // 3}") for i in range(60)]
        adapt = list(range(0, 60, 2)) + list(range(1, 60, 6))
        tr, va = explore.oracle_split(rows, sorted(adapt), seed=1)
        self.assertEqual(set(tr) | set(va), set(adapt))
        self.assertFalse({rows[i]["group"] for i in tr} & {rows[i]["group"] for i in va})
        self.assertAlmostEqual(explore.gap_closed(0.3, 0.2, 0.6), 0.25)
        self.assertTrue(np.isnan(explore.gap_closed(0.3, 0.6, 0.5)))


class TestJetsonBundleAndPaperPack(unittest.TestCase):
    def test_jetson_scripts_are_strict_python36_and_hardswish_exact(self):
        import ast
        import torch
        import torch.nn as nn
        from paper import export_jetson_bundle as ejb

        # Verify strict Python 3.6 syntax compatibility for every script shipped to Jetson Nano 4GB
        ast.parse(ejb.NANO_CPU_BENCH_PY, filename="bench_cpu_postproc.py", feature_version=(3, 6))
        ast.parse(ejb.NANO_PARSE_PY, filename="parse_nano_stageD.py", feature_version=(3, 6))

        # Verify Hardswish/Hardsigmoid decomposition matches PyTorch to <1e-6 and removes native ops
        toy = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Hardswish(), nn.Hardsigmoid()).eval()
        toy_trt = ejb.replace_hard_activations_for_trt82(toy).eval()
        self.assertFalse(any(isinstance(m, (nn.Hardswish, nn.Hardsigmoid)) for m in toy_trt.modules()))
        x = torch.randn(1, 3, 16, 16)
        with torch.no_grad():
            diff = float((toy(x) - toy_trt(x)).abs().max().item())
        self.assertLess(diff, 1e-6)

        # Verify IADStudent static opset-13 ONNX export + ORT parity (if onnx/onnxruntime installed)
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
        except ImportError:
            return
        from paper.iad_student import IADStudent
        net = IADStudent(chs=(16, 24, 32, 48), r_max=0.85).eval()
        with tempfile.TemporaryDirectory() as td:
            info = ejb.export_trt82_onnx(
                net,
                (torch.rand(1, 6, 64, 64), torch.randn(1, 4, 8, 8)),
                ["x_256", "noise_32"],
                ["r_map"],
                Path(td) / "iad_tiny.onnx",
            )
            self.assertLess(info["ort_max_diff"], 1e-4)
            self.assertLessEqual(info["ir_version"], 7)

    def test_paper_pack_figures_and_latex_tables_smoke(self):
        import pandas as pd
        from paper import make_paper_pack as mpp

        # Visual overlay helpers work cleanly on 1-px skeletons
        rgb = np.full((32, 32, 3), 120, np.uint8)
        gt = np.zeros((32, 32), np.uint8); gt[5:25, 10] = 1
        pr = np.zeros((32, 32), np.uint8); pr[5:25, 11] = 1
        roi = np.ones((32, 32), np.uint8)
        ov = mpp._tp_fp_fn_overlay(rgb, gt, pr, roi)
        self.assertEqual(ov.shape, (32, 32, 3))
        ct = mpp._overlay_mask_contour(rgb, gt)
        self.assertEqual(ct.shape, (32, 32, 3))

        try:
            import matplotlib  # noqa: F401
        except ImportError:
            return

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            dev_dir = td / "dev"
            conf_dir = td / "conf"
            fig_dir = td / "figs"
            tab_dir = td / "tabs"
            (dev_dir / "quality").mkdir(parents=True)
            (conf_dir / "confirm").mkdir(parents=True)
            (conf_dir / "vm_uda" / "results" / "target_vm_core_edge").mkdir(parents=True)
            (conf_dir / "explore" / "results" / "explore_dacs").mkdir(parents=True)
            (conf_dir / "explore" / "results" / "explore_oracle").mkdir(parents=True)

            # Minimal synthetic fixtures for Fig 1, Fig 4, Fig 5, and Tables
            rng = np.random.default_rng(0)
            pd.DataFrame({
                "arm": ["ours_strong"] * 6 + ["core_edge_strong"] * 6,
                "delta_dice": rng.normal(0.01, 0.01, 12),
                "kid": rng.uniform(0.01, 0.05, 12),
                "lapvar_median": rng.uniform(5.0, 20.0, 12),
                "align_iou_median": np.linspace(0.2, 0.8, 12),
            }).to_csv(dev_dir / "quality" / "utility_vs_quality.csv", index=False)

            pd.DataFrame([
                dict(tier="T1_generative_vs_cutpaste", vs="target_vm_cutpaste", delta_f1=0.045, ci_lo=0.034, ci_hi=0.056, p=0.0, wins="12/12", delta_guard=0.010, guard_ok=True, tested=True, confirmed=True),
                dict(tier="T2_adaptation_vs_source", vs="source_core_edge_ccicenc", delta_f1=0.039, ci_lo=0.026, ci_hi=0.052, p=0.0, wins="12/12", delta_guard=0.044, guard_ok=True, tested=True, confirmed=True),
                dict(tier="T3_vs_confidence_pseudo_labels", vs="target_pseudo_conf", delta_f1=0.033, ci_lo=0.007, ci_hi=0.059, p=0.0189, wins="10/12", delta_guard=0.040, guard_ok=True, tested=True, confirmed=True),
            ]).to_csv(conf_dir / "confirm" / "primary.csv", index=False)

            pd.DataFrame([
                dict(a="target_vm_core_edge", b=b, target="pooled", model=m, metric="f1_tol2",
                     delta=0.04, lo=0.02, hi=0.06, p=0.001, wins="12/12")
                for b in ("target_vm_negonly", "target_unvetoed", "target_vm_cutpaste", "source_core_edge_ccicenc", "target_pseudo_conf")
                for m in ("mobilenetv3_unet", "resnet18_unet")
            ]).to_csv(conf_dir / "confirm" / "secondary.csv", index=False)

            rl = []
            for arm in ("source_core_edge_ccicenc", "target_vm_core_edge", "target_vm_iad"):
                for rep in range(3):
                    for mod in ("mobilenetv3_unet", "resnet18_unet"):
                        for tgt in ("crkwh100", "crackls315", "stone331"):
                            rl.append(dict(arm=arm, rep=rep, model=mod, seed=0, target=tgt,
                                           f1_tol2=0.15, ap_tol2=0.12, ap_full=0.02, ods_f1_tol2=0.20, dice=0.10))
            pd.DataFrame(rl).to_csv(conf_dir / "confirm" / "results_long.csv", index=False)

            cdf = mpp.make_fig1_quality_vs_utility(dev_dir, fig_dir)
            self.assertIsNotNone(cdf)
            mpp.make_fig4_sealed_forest(conf_dir, fig_dir)
            mpp.make_fig5_sealed_per_target_dacs(conf_dir, fig_dir)
            eff, ninfo = mpp.make_fig6_efficiency_pareto(dev_dir, fig_dir)
            mpp.write_latex_tables(dev_dir, conf_dir, tab_dir, cdf, eff, ninfo)

            self.assertTrue((fig_dir / "fig1_quality_vs_utility.pdf").exists())
            self.assertTrue((fig_dir / "fig4_sealed_confirmatory_forest.pdf").exists())
            self.assertTrue((fig_dir / "fig5_sealed_per_target_and_dacs.pdf").exists())
            self.assertTrue((tab_dir / "tab2_sealed_primary.tex").exists())
            self.assertTrue((tab_dir / "tab3_sealed_all_arms.tex").exists())
            self.assertIn(r"\textbf{Confirmed}", (tab_dir / "tab2_sealed_primary.tex").read_text())


if __name__ == "__main__":
    unittest.main()
