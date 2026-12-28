"""Configuration and result dataclasses for the 3-stage USADA solver."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ContactData:
    """Upper-triangle positive contact map at a single genomic resolution."""

    rows: np.ndarray
    cols: np.ndarray
    vals: np.ndarray
    valid_bins: np.ndarray
    res_bp: int
    raw_vals: np.ndarray | None = None


@dataclass(frozen=True)
class StageResult:
    """Reconstructed 3D coordinates and diagnostics for one USADA stage."""

    bins: np.ndarray
    points: np.ndarray
    loss: float
    mds_loss: float
    elapsed_s: float
    res_bp: int
    closures: int = 0


@dataclass(frozen=True)
class ReconstructionResult:
    """Full 3-stage (1-indexed) USADA reconstruction outputs."""

    stage1: StageResult | None  # 500 kb global scaffold (None if 2-stage)
    stage2: StageResult  # 50 kb mid-scale
    stage3: StageResult  # 5 kb fine-scale
    config: USADAConfig
    stage2_cutoff_mb: float
    stage3_cutoff_mb: float

    def save_npz(self, path: str | Path, *, save_all_stages: bool = False) -> Path:
        """Save final 5 kb coordinates (and optionally coarser stages) to .npz."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "bins": self.stage3.bins.astype(np.int64),
            "points": self.stage3.points.astype(np.float32),
            "res_bp": np.int64(self.stage3.res_bp),
            "stage2_cutoff_mb": np.float64(self.stage2_cutoff_mb),
            "stage3_cutoff_mb": np.float64(self.stage3_cutoff_mb),
            "config_json": np.array(json.dumps(asdict(self.config))),
        }
        if save_all_stages:
            payload["stage2_bins"] = self.stage2.bins.astype(np.int64)
            payload["stage2_points"] = self.stage2.points.astype(np.float32)
            if self.stage1 is not None:
                payload["stage1_bins"] = self.stage1.bins.astype(np.int64)
                payload["stage1_points"] = self.stage1.points.astype(np.float32)
        np.savez_compressed(out, **payload)
        return out


@dataclass(frozen=True)
class USADAConfig:
    """Configuration for the unified 3-stage USADA solver.

    Defaults match the validated 1-sig-fig configuration in ``configs/usada.yaml``:
      - Stage 1 (500 kb): Adam+Cosine, 750 ep, alpha=0.55, unit-median targets.
      - Stage 2 (50 kb): Adam+Cosine, 100 ep, <=15 Mb + 0.5*500kb centroids.
      - Stage 3 (5 kb): L-BFGS (15 Adam warm-up + 150 L-BFGS iters), <=2 Mb
        C^0.35-weighted 1/t + 1.0*50kb block-centroid anchoring + 0.1*R_0 +
        0.1*bond regularization.
    """

    # 3-stage resolution hierarchy (1-indexed: Stage 1 -> Stage 2 -> Stage 3)
    multiscale_coarse: bool = True
    stage1_res_bp: int = 500_000
    stage2_res_bp: int = 50_000
    stage3_res_bp: int = 5_000

    # Per-stage genomic separation horizons (or auto-derived from Poisson SNR)
    auto_snr_cutoffs: bool = False
    stage2_max_sep_mb: float = 15.0
    stage2_min_snr: float = 2.5
    stage3_max_sep_mb: float = 2.0
    stage3_min_snr: float = 0.75
    coarse_weight: float = 0.5
    coarse_min_sep_factor: float = 0.8
    min_coarse_pairs: int = 20

    # Conversion exponents: target squared distance = C^(-2 * alpha)
    alpha_stage1: float = 0.55
    alpha_stage2: float = 0.55
    alpha_stage3: float = 0.67  # C^(-2 * alpha_stage3)
    stage3_snr_alpha_bg_boost: float = 0.08  # +0.08 -> 0.75 at med_kr >= 4
    stage3_snr_alpha_oe_boost: float = 0.33  # +0.33 -> 1.00 at med_kr >= 4

    # Unified Adam+Cosine optimizer settings (Stages 1 & 2)
    init_mode: str = "hilbert"
    stage1_epochs: int = 750
    stage1_restarts: int = 5
    stage1_screen_epochs: int = 200
    stage2_epochs: int = 100
    peak_lr: float = 0.05
    min_lr: float = 1e-4
    adam_betas: tuple[float, float] = (0.9, 0.999)
    w_curv_coarse: float = 0.005
    w_dist_coarse: float = 1.0

    # Stage 3 (5 kb) refinement
    stage3_optimizer: str = "lbfgs"  # "lbfgs" or "adam_cosine"
    stage3_contact_power: float = 0.35  # C^p contact weighting (0.0 = unweighted)
    stage3_sep_power: float = 0.25  # sep^-q separation balancing (0.0 = disabled)
    stage3_epochs: int = 100
    stage3_peak_lr: float = 0.05
    stage3_lbfgs_warmup_steps: int = 15
    stage3_lbfgs_max_iter: int = 150
    stage3_lbfgs_history: int = 20
    stage3_coupling: str = "centroid_dist"  # "centroid_dist" or "centroid_contacts"
    stage3_w_couple: float = 1.0
    stage3_n_anchors: int = 100_000
    stage3_anchor_mid_max_mb: float = 20.0
    stage3_w_insul: float = 0.1
    stage3_insul_min_sep: int = 10
    stage3_insul_max_sep: int = 200
    stage3_insul_quantile: float = 0.75
    stage3_n_neg: int = 100_000
    stage3_w_bond: float = 0.1
    stage3_w_curv_fine: float = 0.0

    # Reproducibility & input balancing
    seed: int = 58
    balancing: str = "KR"

    def __post_init__(self) -> None:
        if (
            self.stage1_res_bp <= 0
            or self.stage2_res_bp <= 0
            or self.stage3_res_bp <= 0
        ):
            raise ValueError("All resolutions must be positive integers")
        if self.stage1_res_bp % self.stage2_res_bp != 0:
            raise ValueError("stage1_res_bp must be a multiple of stage2_res_bp")
        if self.stage2_res_bp % self.stage3_res_bp != 0:
            raise ValueError("stage2_res_bp must be a multiple of stage3_res_bp")
        if self.init_mode not in {"hilbert", "random"}:
            raise ValueError(f"Unsupported init_mode: {self.init_mode!r}")
        if self.stage3_optimizer not in {"adam_cosine", "lbfgs"}:
            raise ValueError(f"Unsupported stage3_optimizer: {self.stage3_optimizer!r}")
        if self.stage3_coupling not in {"centroid_dist", "centroid_contacts"}:
            raise ValueError(f"Unsupported stage3_coupling: {self.stage3_coupling!r}")
        if self.stage2_max_sep_mb <= 0 or self.stage3_max_sep_mb <= 0:
            raise ValueError("Separation cutoffs must be positive")
        if self.coarse_weight < 0 or self.stage3_w_couple < 0:
            raise ValueError("Coupling weights must be nonnegative")
        if self.alpha_stage1 <= 0 or self.alpha_stage2 <= 0 or self.alpha_stage3 <= 0:
            raise ValueError("Conversion exponents alpha_* must be positive")
        if self.stage3_contact_power < 0 or self.stage3_sep_power < 0:
            raise ValueError(
                "stage3_contact_power and stage3_sep_power must be nonnegative"
            )
        if self.stage3_snr_alpha_bg_boost < 0 or self.stage3_snr_alpha_oe_boost < 0:
            raise ValueError("stage3_snr_alpha_*_boost must be nonnegative")
        if (
            self.stage1_epochs < 0
            or self.stage2_epochs < 0
            or self.stage3_epochs < 0
            or self.stage3_lbfgs_warmup_steps < 0
            or self.stage3_lbfgs_max_iter < 0
        ):
            raise ValueError("Epoch and iteration counts must be nonnegative")
        if self.stage1_restarts < 1 or self.stage1_screen_epochs < 1:
            raise ValueError("stage1_restarts and stage1_screen_epochs must be >= 1")
        if self.stage3_lbfgs_history <= 0:
            raise ValueError("stage3_lbfgs_history must be positive")
        if self.peak_lr <= 0 or self.stage3_peak_lr <= 0 or self.min_lr < 0:
            raise ValueError("Learning rates must satisfy peak_lr > 0 and min_lr >= 0")
        if (
            self.w_dist_coarse < 0
            or self.w_curv_coarse < 0
            or self.stage3_w_insul < 0
            or self.stage3_w_bond < 0
            or self.stage3_w_curv_fine < 0
        ):
            raise ValueError("Regularization weights must be nonnegative")
        if (
            self.stage3_insul_min_sep <= 0
            or self.stage3_insul_max_sep < self.stage3_insul_min_sep
        ):
            raise ValueError(
                "stage3_insul_min_sep must be > 0 and <= stage3_insul_max_sep"
            )
        if not (0.0 < self.stage3_insul_quantile <= 1.0):
            raise ValueError("stage3_insul_quantile must be in (0, 1]")
        if len(self.adam_betas) != 2:
            raise ValueError(f"adam_betas must have length 2, got {self.adam_betas!r}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> USADAConfig:
        """Instantiate from a plain mapping (e.g. OmegaConf / Hydra container)."""
        kwargs = dict(data)
        if "adam_betas" in kwargs and not isinstance(kwargs["adam_betas"], tuple):
            betas = kwargs["adam_betas"]
            kwargs["adam_betas"] = (float(betas[0]), float(betas[1]))
        return cls(**kwargs)
