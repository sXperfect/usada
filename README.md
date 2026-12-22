# USADA — Unified Scale-Aware Distance Algorithm

Multiscale 3D chromatin reconstruction from Hi-C contact maps (`500 kb -> 50 kb -> 5 kb`) in strictly linear $\mathcal{O}(m)$ memory using one unified relative-$L_1$ squared-distance ($1/t$) contact-fitting kernel and one `Adam+Cosine` optimizer across all stages.

## Highlights

- **3-stage Poisson-SNR-matched hierarchy (`500 kb -> 50 kb -> 5 kb`):** Routes long-range contacts (`>15 Mb`) through denoised `500 kb` block centroids, mid-range contacts (`<=15 Mb`) through `50 kb`, and fine TAD/loop structure (`<=2 Mb`) through `5 kb`, with optional automatic per-diagonal Poisson-SNR cutoff estimation (`solver.auto_snr_cutoffs=true`).
- **Simple, unified optimization:** All three stages share `Adam+Cosine` (`betas=(0.9, 0.999)`, `peak_lr=0.05 -> 1e-4`, `100` epochs/stage), an unweighted $1/t$ fitting loss, and clean 1-significant-digit regularization weights.
- **Fast & low-memory:** Reconstructs a full `5 kb` human chromosome in `2–9 s` on a single GPU (or `<1 min` on CPU) with zero dense $n \times n$ matrices.
- **Hydra-native configuration:** All defaults live in `configs/usada.yaml`, with experiment presets under `configs/exp/` and full CLI override / multirun support.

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
usada mcool=/path/to/IMR90.mcool chrom=chr21 solver.auto_snr_cutoffs=true

# Multi-chromosome sweep across autosomes
usada -m mcool=/path/to/GM12878.mcool chrom=chr1,chr4,chr19,chr21,chr22

# Legacy 2-stage (50 kb -> 5 kb) + L-BFGS ablation mode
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
python -m unittest discover -s tests -v
```

## Citation

If you use USADA in your research, please cite:

> Adhisantoso YG, Ostermann J, Voges J. *USADA: Unified Scale-Aware Distance Algorithm for fast, low-memory 3D chromatin reconstruction from Hi-C.* (2026).
