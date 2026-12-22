"""Hydra-powered CLI entry point for USADA 3D chromatin reconstruction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from usada.config import USADAConfig
from usada.solver import USADASolver, resolve_device

_REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
_CONFIG_DIR = _REPO_CONFIG_DIR if _REPO_CONFIG_DIR.is_dir() else Path.cwd() / "configs"


def build_solver_config(cfg: DictConfig) -> USADAConfig:
    """Convert the ``solver`` section of a Hydra DictConfig into ``USADAConfig``."""
    raw: Any = OmegaConf.to_container(cfg.solver, resolve=True)
    if not isinstance(raw, dict):
        raise TypeError(f"Expected mapping for cfg.solver, got {type(raw).__name__}")
    return USADAConfig.from_dict(raw)


@hydra.main(version_base=None, config_path=str(_CONFIG_DIR), config_name="usada")
def main(cfg: DictConfig) -> None:
    """Run 3-stage USADA from a Hydra configuration."""
    solver_cfg = build_solver_config(cfg)
    device = resolve_device(str(cfg.device))

    result = USADASolver(solver_cfg).reconstruct(
        Path(str(cfg.mcool)),
        str(cfg.chrom),
        device=device,
    )

    if cfg.out is not None:
        out_path = Path(str(cfg.out))
    else:
        run_dir = Path(HydraConfig.get().runtime.output_dir)
        res_kb = solver_cfg.stage3_res_bp // 1000
        out_path = run_dir / f"{cfg.chrom}_usada_{res_kb}kb.npz"

    saved = result.save_npz(out_path, save_all_stages=bool(cfg.save_all_stages))

    s1_info = (
        f"S1({result.stage1.res_bp // 1000}kb): {result.stage1.elapsed_s:.2f}s"
        if result.stage1 is not None
        else "S1: skipped"
    )
    print(
        f"USADA {cfg.chrom} [{device}] | {s1_info} | "
        f"S2({result.stage2.res_bp // 1000}kb, <={result.stage2_cutoff_mb:.1f}Mb): "
        f"{result.stage2.elapsed_s:.2f}s | "
        f"S3({result.stage3.res_bp // 1000}kb, <={result.stage3_cutoff_mb:.1f}Mb, "
        f"{solver_cfg.stage3_optimizer}): {result.stage3.elapsed_s:.2f}s | "
        f"N={len(result.stage3.bins)} -> {saved}"
    )


if __name__ == "__main__":
    main()
