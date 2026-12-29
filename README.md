# USADA: Unified Scale-Aware Distance Algorithm

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Multiscale 3D chromosome reconstruction from Hi-C contact maps (`500 kb -> 50 kb -> 5 kb`) using direct coordinate optimization over selected sparse pairs. USADA avoids dense $n \times n$ distance matrices, requiring $\mathcal{O}(n)$ coordinate storage and $\mathcal{O}(n + m)$ time and working memory per fine-stage iteration.

<p align="center">
  <img src="docs/assets/workflow.png" alt="USADA multiscale 3D chromosome reconstruction workflow" width="92%">
</p>

## Highlights

- **Three-stage multiscale hierarchy (`500 kb -> 50 kb -> 5 kb`):**
  - **Stage 1 (`500 kb`, global territory):** 5-start screening (1 Hilbert curve + 4 random jittered starts, `200` screening iterations) followed by `750` Adam + CosineAnnealing iterations ($\alpha = 0.55$).
  - **Stage 2 (`50 kb`, intermediate refinement):** Mid-range contacts ($\le 15\text{ Mb}$) anchored to Stage 1 `500 kb` block centroids (`100` Adam + CosineAnnealing iterations, $\alpha = 0.55$).
  - **Stage 3 (`5 kb`, joint fine-scale refinement):** Local contacts ($\le 2\text{ Mb}$) with $C^{0.35}$ contact weighting, separation balancing ($s^{-0.25}$), SNR-adaptive exponents ($\alpha_3 = 0.67$, background boost `+0.08`, enriched-peak boost `+0.33`), Stage 2 `50 kb` block-centroid anchoring, zero-contact separation $R_0$, gap-aware bond regularization, and L-BFGS (`15` Adam warm-up + `150` strong-Wolfe iterations).
  - Optional automatic per-diagonal Poisson-SNR cutoff estimation (`solver.auto_snr_cutoffs=true`) for shallower libraries (e.g., IMR90, K562).
- **Fast and memory-efficient:** Reconstructs all 22 GM12878 human autosomes at `5 kb` in **`361.6 s` (`6.03 min`)** on a single NVIDIA GeForce RTX 3090 GPU using at most **`1.08 GiB`** allocated GPU memory (`1.40 GiB` reserved) even on `chr1` and `chr2`, and keeps peak host RSS between **`1.30` and `6.37 GiB`** on 8 CPU threads.
- **Hydra-native and wheel-safe:** All defaults live in `src/usada/configs/usada.yaml` (loaded via `pkg://usada.configs`), with experiment presets under `src/usada/configs/exp/` and full CLI override / multirun support.

## Benchmark Summary (5 kb Human Autosomes)

| Evaluation | Metric | USADA (5 kb) | Notes |
| --- | --- | --- | --- |
| **GM12878 (all 22 autosomes)** | 50 kb-aggregated Spearman $\rho$ (overall / 0.5–2 Mb) | **0.755 / 0.886** | Outperforms H3DG and FLAMINGO across all autosomes |
| **Backbone geometry (all 22)** | KMT remaining vertices / Mean ACN | **$\le 3$ on all 22 / 82.8** | Smooth, low-entanglement 3D backbones |
| **IMR90 `chr21` DNA-MERFISH** | Overall $\rho$ / O/E $\rho$ / $>10\text{ Mb}$ $\rho$ | **0.928 / 0.819 / 0.899** | Mean across 3 initialization seeds |
| **K562 `chr21` chromatin tracing** | Overall $\rho$ / O/E $\rho$ / Calibrated RMSE | **0.960 / 0.750 / 146 nm** | 30 kb probe intervals (`28–30 Mb`) |
| **Sequencing-depth resilience** | IMR90 MERFISH $\rho$ at 25% / 10% reads | **0.883 / 0.850** | Shared-read binomial downsampling (3 seeds) |
| **GM12878 multi-way SPRITE** | 3- / 4- / 5-way matched proximity | **60.49% / 62.14% / 62.69%** | Evaluated on 975,304 groups across all 22 autosomes |
| **Whole-genome GPU runtime** | All 22 autosomes at 5 kb (RTX 3090) | **6.03 min (≤ 1.08 GiB GPU memory)** | `24.1 s` on `chr1`, `22.0 s` on `chr2`, `10.7 s` on `chr21` |

<p align="center">
  <img src="docs/assets/imaging_validation.png" alt="IMR90 chromosome 21 3D reconstruction vs DNA-MERFISH microscopy" width="90%">
  <br>
  <em>IMR90 chr21 models aligned to one measured DNA-MERFISH copy (gray points; L1–L5 mark five fixed probes; dashed line marks equal distances).</em>
</p>

<p align="center">
  <img src="docs/assets/stage_progression.png" alt="USADA three-stage 3D backbone progression on GM12878 chromosome 21" width="90%">
  <br>
  <em>Three-stage USADA optimization progression on GM12878 chr21 with projected loss trajectories and local refinement zoom (14.5–15.6 Mb).</em>
</p>

## Installation

Requires Python 3.11+ and PyTorch 2.1+.

```bash
git clone https://github.com/sXperfect/usada.git
cd usada
pip install -e .
```

For development and running tests:

```bash
pip install -e ".[dev]"
```

## Quickstart (Hydra CLI)

Reconstruct a chromosome from any KR-balanced `.mcool` file:

```bash
usada mcool=/path/to/GM12878.mcool chrom=chr4
```

Use a built-in experiment preset or override any parameter:

```bash
# Automatic Poisson-SNR cutoffs (e.g., shallower library like IMR90)
usada +exp=imr90_auto_snr mcool=/path/to/IMR90.mcool chrom=chr21

# Multi-chromosome sweep across autosomes
usada -m mcool=/path/to/GM12878.mcool chrom=chr1,chr4,chr19,chr21,chr22

# Force CPU execution and custom output path
usada mcool=/path/to/GM12878.mcool chrom=chr21 device=cpu out=chr21_5kb.npz

# Two-stage (50 kb -> 5 kb) ablation preset
usada +exp=legacy_2stage mcool=/path/to/GM12878.mcool chrom=chr21
```

## Python API

```python
from usada import USADAConfig, USADASolver

cfg = USADAConfig(auto_snr_cutoffs=True)
result = USADASolver(cfg).reconstruct("GM12878.mcool", chrom="chr4", device="auto")
result.save_npz("chr4_usada_5kb.npz", save_all_stages=True)
```

You can also pass preloaded `ContactData` objects directly via `USADASolver(cfg).reconstruct_from_contacts(stage2_data, stage3_data, stage1_data=stage1_data, device="auto")`.

## Output Format (`.npz`)

`result.save_npz(path, save_all_stages=True)` writes a compressed NumPy archive containing:

| Key | Shape / Type | Description |
| --- | --- | --- |
| `bins` | `(N,)` `int64` | Original genomic bin indices of retained 5 kb loci |
| `points` | `(N, 3)` `float32` | Reconstructed 3D coordinates at 5 kb resolution |
| `res_bp` | scalar `int64` | Fine resolution in base pairs (`5000`) |
| `stage2_cutoff_mb` | scalar `float64` | Active Stage 2 genomic-separation horizon (Mb) |
| `stage3_cutoff_mb` | scalar `float64` | Active Stage 3 genomic-separation horizon (Mb) |
| `config_json` | scalar `str` | Full serialized `USADAConfig` for reproducibility |
| `stage1_bins`, `stage1_points` | `(N1,)`, `(N1, 3)` | Stage 1 (500 kb) coordinates (when `save_all_stages=True`) |
| `stage2_bins`, `stage2_points` | `(N2,)`, `(N2, 3)` | Stage 2 (50 kb) coordinates (when `save_all_stages=True`) |

## Running Tests & Linting

```bash
ruff check src tests
pytest -v tests/test_usada.py
```

## Citation

If you use USADA in your research, please cite:

```bibtex
@article{adhisantoso2026usada,
  title   = {USADA: Unified scale-aware distance algorithm for multiscale 3D chromosome reconstruction and structural assessment},
  author  = {Adhisantoso, Yeremia Gunawan and Ostermann, J{\"o}rn and Voges, Jan},
  journal = {PLOS Computational Biology},
  year    = {2026},
  note    = {Submitted}
}
```

## License

MIT License. See [LICENSE](LICENSE).
