"""Unit tests for the standalone 3-stage USADA package and Hydra configs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import hydra
import numpy as np

from usada import (
    ContactData,
    USADAConfig,
    USADASolver,
    generate_hilbert_curve,
)
from usada.cli import build_solver_config


def _synthetic_helix_contacts(
    n_bins: int, res_bp: int, alpha: float = 0.55, max_sep: int | None = None
) -> ContactData:
    """Build deterministic upper-triangle positive contacts from a smooth 3D helix."""
    t = np.linspace(0.0, 4.0 * np.pi, n_bins)
    pts = np.column_stack([np.cos(t), np.sin(t), 0.35 * t])
    rows, cols = np.triu_indices(n_bins, k=1)
    if max_sep is not None:
        keep = (cols - rows) <= max_sep
        rows, cols = rows[keep], cols[keep]
    d2 = np.sum((pts[rows] - pts[cols]) ** 2, axis=1) + 1e-4
    vals = np.power(d2, -1.0 / (2.0 * alpha))
    vb = np.arange(n_bins, dtype=np.int64)
    return ContactData(
        rows=rows.astype(np.int64),
        cols=cols.astype(np.int64),
        vals=vals.astype(np.float64),
        valid_bins=vb,
        res_bp=res_bp,
    )


class USADAConfigTests(unittest.TestCase):
    def test_rejects_non_multiple_resolutions(self) -> None:
        with self.assertRaises(ValueError):
            USADAConfig(
                stage1_res_bp=300_000, stage2_res_bp=50_000, stage3_res_bp=7_000
            )
        with self.assertRaises(ValueError):
            USADAConfig(
                stage1_res_bp=250_000, stage2_res_bp=40_000, stage3_res_bp=5_000
            )

    def test_rejects_invalid_enums(self) -> None:
        with self.assertRaises(ValueError):
            USADAConfig(init_mode="unknown")
        with self.assertRaises(ValueError):
            USADAConfig(stage3_optimizer="sgd")
        with self.assertRaises(ValueError):
            USADAConfig(stage3_coupling="invalid")

    def test_from_dict_converts_betas_list(self) -> None:
        cfg = USADAConfig.from_dict({"adam_betas": [0.9, 0.999], "seed": 7})
        self.assertEqual(cfg.adam_betas, (0.9, 0.999))
        self.assertIsInstance(cfg.adam_betas, tuple)
        self.assertEqual(cfg.seed, 7)

    def test_hilbert_curve_shape_and_validation(self) -> None:
        pts = generate_hilbert_curve(32)
        self.assertEqual(pts.shape, (32, 3))
        self.assertTrue(np.isfinite(pts).all())
        with self.assertRaises(ValueError):
            generate_hilbert_curve(0)


class HydraConfigTests(unittest.TestCase):
    def test_default_yaml_matches_dataclass_defaults(self) -> None:
        with hydra.initialize_config_module(
            version_base=None, config_module="usada.configs"
        ):
            cfg = hydra.compose(config_name="usada", overrides=["mcool=/tmp/x.mcool"])
            solver_cfg = build_solver_config(cfg)
            self.assertEqual(solver_cfg, USADAConfig())

    def test_experiment_presets_compose(self) -> None:
        with hydra.initialize_config_module(
            version_base=None, config_module="usada.configs"
        ):
            cfg_imr = hydra.compose(
                config_name="usada",
                overrides=["+exp=imr90_auto_snr", "mcool=/tmp/imr90.mcool"],
            )
            self.assertTrue(build_solver_config(cfg_imr).auto_snr_cutoffs)

            cfg_leg = hydra.compose(
                config_name="usada",
                overrides=["+exp=legacy_2stage", "mcool=/tmp/gm.mcool"],
            )
            self.assertFalse(build_solver_config(cfg_leg).multiscale_coarse)

            cfg_gm = hydra.compose(
                config_name="usada",
                overrides=["+exp=gm12878_3stage", "mcool=/tmp/gm.mcool"],
            )
            self.assertTrue(build_solver_config(cfg_gm).multiscale_coarse)


class USADASolverTests(unittest.TestCase):
    def _small_config(
        self,
        *,
        multiscale_coarse: bool = True,
        stage3_optimizer: str = "adam_cosine",
        stage3_coupling: str = "centroid_dist",
    ) -> USADAConfig:
        return USADAConfig(
            multiscale_coarse=multiscale_coarse,
            stage1_res_bp=500_000,
            stage2_res_bp=50_000,
            stage3_res_bp=5_000,
            stage2_max_sep_mb=1.0,
            stage3_max_sep_mb=0.1,
            min_coarse_pairs=5,
            stage1_epochs=15,
            stage2_epochs=15,
            stage3_optimizer=stage3_optimizer,
            stage3_epochs=15,
            stage3_lbfgs_warmup_steps=3,
            stage3_lbfgs_max_iter=8,
            stage3_coupling=stage3_coupling,
            stage3_insul_min_sep=2,
            stage3_insul_max_sep=10,
            stage3_n_neg=200,
            stage3_n_anchors=200,
            stage3_anchor_mid_max_mb=0.3,
            seed=42,
        )

    def test_three_stage_adam_and_npz_roundtrip(self) -> None:
        s1 = _synthetic_helix_contacts(10, 500_000)
        s2 = _synthetic_helix_contacts(50, 50_000)
        s3 = _synthetic_helix_contacts(120, 5_000, max_sep=30)

        cfg = self._small_config(
            multiscale_coarse=True,
            stage3_optimizer="adam_cosine",
            stage3_coupling="centroid_dist",
        )
        res = USADASolver(cfg).reconstruct_from_contacts(
            s2, s3, stage1_data=s1, device="cpu"
        )
        self.assertIsNotNone(res.stage1)
        assert res.stage1 is not None
        self.assertEqual(res.stage1.points.shape, (10, 3))
        self.assertEqual(res.stage2.points.shape, (50, 3))
        self.assertEqual(res.stage3.points.shape, (120, 3))
        self.assertTrue(np.isfinite(res.stage3.points).all())
        self.assertTrue(np.isfinite(res.stage3.loss))

        with tempfile.TemporaryDirectory() as tmpdir:
            out = res.save_npz(Path(tmpdir) / "chr_test.npz", save_all_stages=True)
            z = np.load(out)
            self.assertEqual(z["points"].shape, (120, 3))
            self.assertEqual(z["stage2_points"].shape, (50, 3))
            self.assertEqual(z["stage1_points"].shape, (10, 3))
            loaded_cfg = json.loads(str(z["config_json"]))
            self.assertEqual(loaded_cfg["stage3_optimizer"], "adam_cosine")

    def test_centroid_contacts_and_lbfgs_toggles(self) -> None:
        s1 = _synthetic_helix_contacts(10, 500_000)
        s2 = _synthetic_helix_contacts(50, 50_000)
        s3 = _synthetic_helix_contacts(120, 5_000, max_sep=30)

        for opt, cpl in [
            ("adam_cosine", "centroid_contacts"),
            ("lbfgs", "centroid_dist"),
        ]:
            cfg = self._small_config(stage3_optimizer=opt, stage3_coupling=cpl)
            res = USADASolver(cfg).reconstruct_from_contacts(
                s2, s3, stage1_data=s1, device="cpu"
            )
            self.assertEqual(res.stage3.points.shape, (120, 3))
            self.assertTrue(np.isfinite(res.stage3.points).all())

    def test_two_stage_and_short_chromosome_fallback(self) -> None:
        s1 = _synthetic_helix_contacts(6, 500_000)
        s2 = _synthetic_helix_contacts(30, 50_000)
        s3 = _synthetic_helix_contacts(80, 5_000, max_sep=25)

        cfg_2 = self._small_config(multiscale_coarse=False)
        res_2 = USADASolver(cfg_2).reconstruct_from_contacts(
            s2, s3, stage1_data=s1, device="cpu"
        )
        self.assertIsNone(res_2.stage1)
        self.assertEqual(res_2.stage3.points.shape, (80, 3))
        self.assertTrue(np.isfinite(res_2.stage3.points).all())

        cfg_short = USADAConfig(
            multiscale_coarse=True,
            stage2_max_sep_mb=50.0,
            stage3_max_sep_mb=0.1,
            min_coarse_pairs=20,
            stage1_epochs=10,
            stage2_epochs=10,
            stage3_epochs=10,
            stage3_insul_min_sep=2,
            stage3_insul_max_sep=10,
            stage3_n_neg=100,
            stage3_n_anchors=100,
            init_mode="random",
            seed=7,
        )
        res_short = USADASolver(cfg_short).reconstruct_from_contacts(
            s2, s3, stage1_data=s1, device="cpu"
        )
        self.assertEqual(res_short.stage3.points.shape, (80, 3))
        self.assertTrue(np.isfinite(res_short.stage3.points).all())

    def test_determinism_same_seed(self) -> None:
        s1 = _synthetic_helix_contacts(8, 500_000)
        s2 = _synthetic_helix_contacts(40, 50_000)
        s3 = _synthetic_helix_contacts(90, 5_000, max_sep=25)
        cfg = self._small_config(multiscale_coarse=True)
        r1 = USADASolver(cfg).reconstruct_from_contacts(
            s2, s3, stage1_data=s1, device="cpu"
        )
        r2 = USADASolver(cfg).reconstruct_from_contacts(
            s2, s3, stage1_data=s1, device="cpu"
        )
        np.testing.assert_allclose(r1.stage3.points, r2.stage3.points, atol=1e-5)

    def test_snr_tapered_targets_telescope_and_unit_bond(self) -> None:
        from usada.solver import _targets_unit_bond

        s3 = _synthetic_helix_contacts(60, 5_000, max_sep=20)
        # When all contacts <= 2.0, w_snr == 0 everywhere so SNR-tapered must telescope
        # identically to the constant-alpha power law (zero ratchet bias).
        low_vals = s3.vals / max(float(s3.vals.max()), 1.0) * 1.8
        t_const = _targets_unit_bond(s3.rows, s3.cols, low_vals, 0.67)
        t_snr_low = _targets_unit_bond(
            s3.rows, s3.cols, low_vals, 0.67, snr_bg_boost=0.08, snr_oe_boost=0.33
        )
        np.testing.assert_allclose(t_snr_low, t_const, rtol=1e-5, atol=1e-6)

        # With high counts (>= 4 at short range), adjacent median remains 1.0 and finite
        adj_scale = max(float(np.median(s3.vals[(s3.cols - s3.rows) == 1])), 1e-8)
        high_vals = s3.vals / adj_scale * 50.0
        t_snr_hi = _targets_unit_bond(
            s3.rows, s3.cols, high_vals, 0.67, snr_bg_boost=0.08, snr_oe_boost=0.33
        )
        self.assertTrue(np.isfinite(t_snr_hi).all())
        adj_med = float(np.median(t_snr_hi[(s3.cols - s3.rows) == 1]))
        self.assertAlmostEqual(adj_med, 1.0, places=5)

        with self.assertRaises(ValueError):
            USADAConfig(stage3_snr_alpha_bg_boost=-0.01)
        with self.assertRaises(ValueError):
            USADAConfig(stage3_snr_alpha_oe_boost=-0.01)

        # Empty input must not raise
        empty = np.array([], dtype=np.int64)
        self.assertEqual(
            len(_targets_unit_bond(empty, empty, np.array([], dtype=np.float64), 0.67)),
            0,
        )

    def test_polymer_reg_finite_gradient_on_coincident_beads(self) -> None:
        import torch

        from usada.solver import _adjacent_masks, _polymer_reg

        pts = torch.nn.Parameter(torch.zeros((8, 3), dtype=torch.float32))
        adj, tri = _adjacent_masks(np.arange(8, dtype=np.int64), 8, torch.device("cpu"))
        loss = _polymer_reg(
            pts, adj, tri, fixed_bond=True, w_bond=1.0, w_curv=0.05
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(pts.grad)
        assert pts.grad is not None
        self.assertTrue(torch.isfinite(pts.grad).all().item())

    def test_config_rejects_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            USADAConfig(stage1_epochs=-1)
        with self.assertRaises(ValueError):
            USADAConfig(peak_lr=0.0)
        with self.assertRaises(ValueError):
            USADAConfig(stage3_insul_min_sep=50, stage3_insul_max_sep=10)
        with self.assertRaises(ValueError):
            USADAConfig(stage3_insul_quantile=1.5)
        with self.assertRaises(ValueError):
            USADAConfig(stage3_sep_power=-0.1)


if __name__ == "__main__":
    unittest.main()
