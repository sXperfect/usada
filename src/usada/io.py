"""Cooler (.mcool) I/O and per-diagonal Poisson SNR horizon estimation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from usada.config import ContactData


def _resolve_chrom_name(clr: Any, chrom: str) -> str:
    if chrom in clr.chromnames:
        return chrom
    alt = f"chr{chrom}" if not chrom.startswith("chr") else chrom[3:]
    if alt in clr.chromnames:
        return alt
    raise KeyError(f"Chromosome {chrom!r} not found in cooler")


def load_cooler_contacts(
    mcool_path: str | Path,
    chrom: str,
    res_bp: int,
    balancing: str = "KR",
) -> ContactData:
    """Load upper-triangle positive balanced contacts from an .mcool file."""
    import cooler

    clr = cooler.Cooler(f"{Path(mcool_path)}::/resolutions/{res_bp}")
    chrom_name = _resolve_chrom_name(clr, chrom)
    mat = clr.matrix(balance=balancing, sparse=True).fetch(chrom_name).tocoo()
    mask = (mat.row < mat.col) & np.isfinite(mat.data) & (mat.data > 0)
    rows = mat.row[mask].astype(np.int64)
    cols = mat.col[mask].astype(np.int64)
    vals = mat.data[mask].astype(np.float64)
    if len(rows) == 0:
        raise ValueError(
            f"No positive {balancing} contacts for {chrom_name} @ {res_bp}"
        )
    raw_vals: np.ndarray | None = None
    if balancing:
        # Only probability-normalized coolers (ICE, adj_med < 1.0) need raw counts
        # for SNR estimation; skip the extra full-matrix read on KR coolers.
        adj_mask = (cols - rows) == 1
        adj_med = (
            float(np.median(vals[adj_mask]))
            if np.any(adj_mask)
            else float(np.median(vals))
        )
        if adj_med < 1.0:
            mat_raw = clr.matrix(balance=False, sparse=True).fetch(chrom_name).tocsr()
            raw_vals = np.asarray(mat_raw[rows, cols]).ravel().astype(np.float64)
    vb = np.unique(np.concatenate([rows, cols])).astype(np.int64)
    return ContactData(
        rows=rows, cols=cols, vals=vals, valid_bins=vb, res_bp=res_bp, raw_vals=raw_vals
    )


def estimate_snr_cutoff_mb(
    mcool_path: str | Path,
    chrom: str,
    res_bp: int,
    min_snr: float,
    balancing: str = "KR",
) -> float:
    """Estimate max separation (Mb) where per-diagonal Poisson SNR >= min_snr."""
    import cooler

    clr = cooler.Cooler(f"{Path(mcool_path)}::/resolutions/{res_bp}")
    chrom_name = _resolve_chrom_name(clr, chrom)
    raw = clr.matrix(balance=False, sparse=True).fetch(chrom_name).tocoo()
    bdf = clr.bins().fetch(chrom_name)
    if balancing in bdf.columns:
        w_col = balancing
    elif "weight" in bdf.columns:
        w_col = "weight"
    else:
        raise KeyError(
            f"Neither balancing column {balancing!r} nor 'weight' found in cooler bins "
            f"(available: {list(bdf.columns)})"
        )
    weights = bdf[w_col].to_numpy()
    valid = np.isfinite(weights) & (weights > 0)
    vb = np.flatnonzero(valid)

    m = (raw.row < raw.col) & (raw.data > 0) & valid[raw.row] & valid[raw.col]
    seps_mb = (raw.col[m] - raw.row[m]) * (res_bp / 1e6)
    vals = raw.data[m].astype(np.float64)

    edges = np.array(
        [
            0.05,
            0.1,
            0.25,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            5.0,
            10.0,
            15.0,
            20.0,
            30.0,
            50.0,
            80.0,
            120.0,
            200.0,
        ]
    )
    last_good_hi = float(res_bp / 1e6 * 20)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        if hi * 1e6 < res_bp:
            continue
        mb = (seps_mb >= lo) & (seps_mb < hi)
        if int(mb.sum()) < 20:
            continue
        d_lo = max(1, int(np.ceil(lo * 1e6 / res_bp)))
        d_hi = max(d_lo + 1, int(np.ceil(hi * 1e6 / res_bp)))
        n_tot = int(
            np.sum(np.searchsorted(vb, vb + d_hi) - np.searchsorted(vb, vb + d_lo))
        )
        if n_tot <= 0:
            continue
        snr = float(np.sqrt(float(np.sum(vals[mb])) / n_tot))
        if snr >= min_snr:
            last_good_hi = float(hi)
        else:
            break
    return last_good_hi
