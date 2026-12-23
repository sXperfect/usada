# USADA — Unified Scale-Aware Distance Algorithm

Multiscale 3D chromatin reconstruction from Hi-C contact maps (`500 kb -> 50 kb -> 5 kb`) in strictly linear $\mathcal{O}(m)$ memory using one unified relative-$L_1$ squared-distance ($1/t$) contact-fitting kernel.

## Highlights

- **3-stage Poisson-SNR-matched hierarchy (`500 kb -> 50 kb -> 5 kb`):**
  - **Stage 1 (`500 kb`):** Hilbert-initialized global scaffold (`Adam+Cosine`, `750` epochs, $\alpha = 0.55$).
  - **Stage 2 (`50 kb`):** Mid-range contacts (`<= 15 Mb`) coupled to Stage 1 `500 kb` block centroids (`Adam+Cosine`, `100` epochs, $\alpha = 0.55$).
  - **Stage 3 (`5 kb`):** Fine TAD/loop structure (`<= 2 Mb`) with $C^{0.35}$ contact weighting, data-driven SNR-signed $\alpha(s)$ (`stage3_snr_alpha_bg_boost=0.08`, `stage3_snr_alpha_oe_boost=0.33`), Stage 2 `50 kb` block-centroid anchoring, zero-contact separation $R_0$, and L-BFGS (`15` Adam warm-up + `150` strong-Wolfe iterations).
  - Optional automatic per-diagonal Poisson-SNR cutoff estimation (`solver.auto_snr_cutoffs=true`) for shallower libraries (e.g. IMR90, K562).
- **Fast & low-memory:** Reconstructs all 22 GM12878 human autosomes at `5 kb` in `~163 s` GPU solver time (`2–14 s` per chromosome) with zero dense $n \times n$ matrices.
- **Hydra-native & wheel-safe:** All defaults live in `src/usada/configs/usada.yaml` (loaded via `pkg://usada.configs`), with experiment presets under `src/usada/configs/exp/` and full CLI override / multirun support.

## Installation

```bash
pip install -e .
```

## Quickstart (Hydra CLI)

Reconstruct a chromosome from any `.mcool` file:

```bash
usada mcool=/path/to/GM12878.mcool chrom=chr4
```

Use a built-in experiment preset or override any parameter:

```bash
# Automatic Poisson-SNR cutoffs (e.g. shallower library like IMR90)
usada +exp=imr90_auto_snr mcool=/path/to/IMR90.mcool chrom=chr21

# Multi-chromosome sweep across autosomes
usada -m mcool=/path/to/GM12878.mcool chrom=chr1,chr4,chr19,chr21,chr22

# Legacy 2-stage (50 kb -> 5 kb) ablation mode
usada +exp=legacy_2stage mcool=/path/to/GM12878.mcool chrom=chr21
```

## Python API

```python
from usada import USADAConfig, USADASolver

cfg = USADAConfig(auto_snr_cutoffs=True)
result = USADASolver(cfg).reconstruct("GM12878.mcool", chrom="chr4", device="auto")
result.save_npz("chr4_usada_5kb.npz", save_all_stages=True)
```

## Running Tests

```bash
pytest -q tests/test_usada.py
```

## Citation

If you use USADA in your research, please cite:

> Adhisantoso YG, Ostermann J, Voges J. *USADA: Unified Scale-Aware Distance Algorithm for fast, low-memory 3D chromatin reconstruction from Hi-C.* (2026).
