"""Multi-scale USADA (500 kb -> 50 kb -> 5 kb) 3D chromatin reconstruction solver.

Uses one unified relative-L1 1/t contact-fitting kernel across all three
1-indexed genomic scales:
  - Stage 1 (coarse, default 500 kb): Adam+Cosine denoised global chromosome
    scaffold (5-start screening + polish).
  - Stage 2 (backbone refinement, default 50 kb): Adam+Cosine on contacts
    <= stage2_max_sep_mb coupled with Stage 1 coarse block-centroid distances
    via the exact same 1/t loss (falls back cleanly on short chromosomes).
  - Stage 3 (joint fine-scale refinement, default 5 kb): territory-matched
    upsampling followed by Adam warm-up + L-BFGS on C^zeta s^-q-weighted 1/t
    contacts (<= stage3_max_sep_mb) with SNR-adaptive target distances, Stage 2
    50 kb block-centroid anchoring, zero-count separation R_0, and bond spacing.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from usada.config import ContactData, ReconstructionResult, StageResult, USADAConfig
from usada.hilbert import generate_hilbert_curve
from usada.io import estimate_snr_cutoff_mb, load_cooler_contacts


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve 'auto' to CUDA if available, else CPU."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _targets_unit_median(vals: np.ndarray, alpha: float) -> np.ndarray:
    """Convert contacts to squared-distance targets with median distance = 1.0."""
    traw = np.power(np.maximum(vals, 1e-12), -2.0 * alpha)
    s0 = float(np.median(np.sqrt(traw)))
    return (traw / max(s0**2, 1e-12)).astype(np.float32)


def _targets_unit_bond(
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    alpha: float,
    *,
    snr_bg_boost: float = 0.0,
    snr_oe_boost: float = 0.0,
    raw_vals: np.ndarray | None = None,
) -> np.ndarray:
    """Convert contacts to squared-distance targets with median adjacent step = 1.

    When ``snr_bg_boost`` or ``snr_oe_boost`` is positive, applies a smooth
    data-driven SNR taper based on per-separation median raw contact count
    (falling back to ``vals`` when ``raw_vals`` is omitted):
      - ``w_snr(s) = clip((log2(med(C_raw(s))) - 1) / 2, 0, 1)``
      - ``alpha_bg(s) = alpha + snr_bg_boost * w_snr(s)`` integrated with signed
        log-contact differences (zero ratchet bias; exact telescope when constant)
      - ``alpha_oe(s) = alpha + snr_oe_boost * w_snr(s)`` on within-band O/E.
    """
    if len(vals) == 0:
        return np.array([], dtype=np.float32)
    seps = cols - rows
    v_safe = np.maximum(vals.astype(np.float64), 1e-12)

    if snr_bg_boost == 0.0 and snr_oe_boost == 0.0:
        traw = np.power(v_safe, -2.0 * alpha)
        adj = seps == 1
        s0 = (
            float(np.median(np.sqrt(traw[adj])))
            if np.any(adj)
            else float(np.median(np.sqrt(traw)))
        )
        return (traw / max(s0**2, 1e-12)).astype(np.float32)

    max_sep = int(seps.max()) + 1
    order = np.argsort(seps, kind="mergesort")
    seps_sorted = seps[order]
    vals_sorted = v_safe[order]
    uniq_s, split_idx = np.unique(seps_sorted, return_index=True)
    groups = np.split(vals_sorted, split_idx[1:])
    med_by_sep = np.full(max_sep, np.nan, dtype=np.float64)
    for s_val, g in zip(uniq_s, groups, strict=True):
        med_by_sep[int(s_val)] = float(np.median(g))

    valid = np.where(np.isfinite(med_by_sep) & (med_by_sep > 0))[0]
    if len(valid) == 0:
        return np.ones_like(vals, dtype=np.float32)
    s_grid = np.arange(max_sep, dtype=np.float64)
    log_c_bar = np.interp(s_grid, valid.astype(np.float64), np.log(med_by_sep[valid]))
    c_bar_grid = np.exp(log_c_bar)

    adj_mask_s = seps == 1
    adj_med_val = (
        float(np.median(v_safe[adj_mask_s]))
        if np.any(adj_mask_s)
        else float(np.median(v_safe))
    )
    use_raw_for_snr = (
        raw_vals is not None
        and len(raw_vals) == len(vals)
        and adj_med_val < 1.0
    )
    if use_raw_for_snr:
        assert raw_vals is not None
        raw_sorted = np.maximum(raw_vals.astype(np.float64)[order], 1e-12)
        raw_groups = np.split(raw_sorted, split_idx[1:])
        raw_med = np.full(max_sep, np.nan, dtype=np.float64)
        for s_val, g in zip(uniq_s, raw_groups, strict=True):
            raw_med[int(s_val)] = float(np.median(g))
        valid_r = np.where(np.isfinite(raw_med) & (raw_med > 0))[0]
        snr_ref = (
            np.exp(
                np.interp(s_grid, valid_r.astype(np.float64), np.log(raw_med[valid_r]))
            )
            if len(valid_r) > 0
            else c_bar_grid
        )
    else:
        snr_ref = c_bar_grid

    w_snr_grid = np.clip(
        (np.log2(np.maximum(snr_ref, 1e-12)) - 1.0) / 2.0, 0.0, 1.0
    )
    a_bg_grid = alpha + snr_bg_boost * w_snr_grid
    a_oe_grid = alpha + snr_oe_boost * w_snr_grid

    dlog_c = log_c_bar[:-1] - log_c_bar[1:]
    log_d_bg = np.zeros(max_sep, dtype=np.float64)
    log_d_bg[1:] = np.cumsum(a_bg_grid[:-1] * dlog_c)
    if max_sep > 1:
        log_d_bg -= log_d_bg[1]

    c_bar = c_bar_grid[seps]
    oe = v_safe / np.maximum(c_bar, 1e-12)
    log_t_sq = 2.0 * log_d_bg[seps] - 2.0 * a_oe_grid[seps] * np.log(
        np.maximum(oe, 1e-12)
    )
    t_sq = np.exp(np.clip(log_t_sq, -30.0, 30.0))

    adj = seps == 1
    s0_sq = float(np.median(t_sq[adj])) if np.any(adj) else float(np.median(t_sq))
    return (t_sq / max(s0_sq, 1e-12)).astype(np.float32)


def _scale_match_init(
    pts: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    targ_sq: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Isotropically scale initial 3D coordinates to match median target distances."""
    n = len(rows)
    if n > 100_000:
        idx = np.random.default_rng(seed + 7).choice(n, size=100_000, replace=False)
        r, c, t = rows[idx], cols[idx], targ_sq[idx]
    else:
        r, c, t = rows, cols, targ_sq
    d_init = np.linalg.norm(pts[r] - pts[c], axis=1)
    d_targ = np.sqrt(np.maximum(t, 1e-12))
    ok = (d_init > 1e-6) & (d_targ > 1e-6)
    scale = float(np.median(d_targ[ok] / d_init[ok])) if np.any(ok) else 1.0
    return (pts * scale).astype(np.float32)


def _init_coordinates(n_bins: int, init_mode: str, seed: int) -> np.ndarray:
    if init_mode == "hilbert":
        pts = np.asarray(generate_hilbert_curve(n_bins), dtype=np.float64)
    else:
        pts = np.random.default_rng(seed).normal(0.0, 1.0, size=(n_bins, 3))
    pts -= pts.mean(axis=0, keepdims=True)
    rg = float(np.sqrt(np.mean(np.sum(pts**2, axis=1))))
    return (pts / max(rg, 1e-8) * 0.6).astype(np.float32)


def _interp_stage_coords(
    src_bins: np.ndarray,
    src_pts: np.ndarray,
    src_res_bp: int,
    dst_n_bins: int,
    dst_res_bp: int,
) -> np.ndarray:
    """Interpolate coarse coordinates with linear telomere extrapolation.

    Linear extrapolation beyond the first/last coarse bin centers avoids flat
    clamping (which stacks multiple telomeric bins onto a single 3D point and
    can trigger Stage 2/3 telomere hairpins).
    """
    src_pos = src_bins.astype(np.float64) * src_res_bp + 0.5 * src_res_bp
    dst_pos = np.arange(dst_n_bins, dtype=np.float64) * dst_res_bp + 0.5 * dst_res_bp
    out = np.column_stack(
        [np.interp(dst_pos, src_pos, src_pts[:, dim]) for dim in range(3)]
    )
    if len(src_pos) >= 2:
        left = dst_pos < src_pos[0]
        if np.any(left):
            slope_l = (src_pts[1] - src_pts[0]) / max(src_pos[1] - src_pos[0], 1.0)
            out[left] = (
                src_pts[0][None, :]
                + (dst_pos[left] - src_pos[0])[:, None] * slope_l[None, :]
            )
        right = dst_pos > src_pos[-1]
        if np.any(right):
            slope_r = (src_pts[-1] - src_pts[-2]) / max(src_pos[-1] - src_pos[-2], 1.0)
            out[right] = (
                src_pts[-1][None, :]
                + (dst_pos[right] - src_pos[-1])[:, None] * slope_r[None, :]
            )
    return out


def _seed_everything(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def _adjacent_masks(
    vb: np.ndarray, n_bins: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    full_mask = np.zeros(n_bins, dtype=bool)
    full_mask[vb] = True
    adj = torch.tensor(full_mask[:-1] & full_mask[1:], dtype=torch.bool, device=device)
    tri = torch.tensor(
        full_mask[:-2] & full_mask[1:-1] & full_mask[2:],
        dtype=torch.bool,
        device=device,
    )
    return adj, tri


def _small_gap_bridge_tensors(
    vb: np.ndarray,
    device: torch.device,
    max_gap: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Build index/target tensors for valid bins across 2..max_gap gaps."""
    if len(vb) < 2 or max_gap < 2:
        return None
    gaps = np.diff(vb)
    gmask = (gaps >= 2) & (gaps <= max_gap)
    if not np.any(gmask):
        return None
    g_left = torch.tensor(vb[:-1][gmask], dtype=torch.long, device=device)
    g_right = torch.tensor(vb[1:][gmask], dtype=torch.long, device=device)
    g_targ = torch.tensor(
        np.sqrt(gaps[gmask].astype(np.float32)), dtype=torch.float32, device=device
    )
    return g_left, g_right, g_targ


def _polymer_reg(
    pts: torch.Tensor,
    adj_mask: torch.Tensor,
    triple_mask: torch.Tensor,
    *,
    fixed_bond: bool,
    w_bond: float,
    w_curv: float,
    gap_bridge: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    diff_adj = pts[1:][adj_mask] - pts[:-1][adj_mask]
    steps = torch.sqrt(torch.sum(diff_adj * diff_adj, dim=1) + 1e-12)
    if len(steps) > 1 and w_bond > 0:
        if fixed_bond:
            bond_l = torch.mean((steps - 1.0) ** 2)
        else:
            bond_l = 0.05 * torch.var(steps) / (torch.mean(steps) ** 2 + 1e-8)
        if fixed_bond and gap_bridge is not None:
            g_left, g_right, g_targ = gap_bridge
            diff_g = pts[g_right] - pts[g_left]
            steps_g = torch.sqrt(torch.sum(diff_g * diff_g, dim=1) + 1e-12)
            bond_l = bond_l + torch.sum(((steps_g - g_targ) / g_targ) ** 2) / float(
                len(steps)
            )
    else:
        bond_l = pts.new_zeros(())

    if bool(triple_mask.any()) and w_curv > 0:
        v1 = (pts[1:-1] - pts[:-2])[triple_mask]
        v2 = (pts[2:] - pts[1:-1])[triple_mask]
        n1 = torch.sqrt(torch.sum(v1 * v1, dim=1) + 1e-12)
        n2 = torch.sqrt(torch.sum(v2 * v2, dim=1) + 1e-12)
        curv_l = torch.mean(1.0 - torch.sum(v1 * v2, dim=1) / (n1 * n2 + 1e-8))
    else:
        curv_l = pts.new_zeros(())
    return w_bond * bond_l + w_curv * curv_l


def _centroid_mds_loss(
    pts: torch.Tensor,
    t_vb: torch.Tensor,
    t_blk: torch.Tensor,
    t_blk_counts: torch.Tensor,
    n_blocks: int,
    t_r: torch.Tensor,
    t_c: torch.Tensor,
    t_targ: torch.Tensor,
) -> torch.Tensor:
    centroids = torch.zeros((n_blocks, 3), dtype=pts.dtype, device=pts.device)
    centroids.index_add_(0, t_blk, pts[t_vb])
    centroids = centroids / t_blk_counts
    pred_sq = torch.sum((centroids[t_r] - centroids[t_c]) ** 2, dim=1)
    return torch.mean(torch.abs(pred_sq - t_targ) / (t_targ + 1e-6))


def _run_stage1_trial(
    init_pts: np.ndarray,
    t_r: torch.Tensor,
    t_c: torch.Tensor,
    t_t: torch.Tensor,
    adj_mask: torch.Tensor,
    triple_mask: torch.Tensor,
    cfg: USADAConfig,
    dev: torch.device,
    n_epochs: int,
    seed: int,
) -> tuple[np.ndarray, float, float]:
    """Run one Stage 1 Adam+Cosine optimization trial from ``init_pts``."""
    _seed_everything(seed, dev)
    pts_param = torch.nn.Parameter(
        torch.tensor(init_pts, dtype=torch.float32, device=dev)
    )
    opt = torch.optim.Adam([pts_param], lr=cfg.peak_lr, betas=cfg.adam_betas, eps=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(n_epochs, 1), eta_min=cfg.min_lr
    )
    loss = mds = pts_param.new_zeros(())
    for _ in range(n_epochs):
        opt.zero_grad(set_to_none=True)
        pred_sq = torch.sum((pts_param[t_r] - pts_param[t_c]) ** 2, dim=1)
        mds = torch.mean(torch.abs(pred_sq - t_t) / (t_t + 1e-8))
        reg = _polymer_reg(
            pts_param,
            adj_mask,
            triple_mask,
            fixed_bond=False,
            w_bond=cfg.w_dist_coarse,
            w_curv=cfg.w_curv_coarse,
        )
        loss = mds + reg
        loss.backward()
        opt.step()
        sched.step()
    return (
        pts_param.detach().cpu().numpy().astype(np.float32),
        float(loss.detach().cpu()),
        float(mds.detach().cpu()),
    )


def fit_stage1_coarse(
    stage1_data: ContactData,
    cfg: USADAConfig,
    device: str | torch.device = "auto",
) -> StageResult:
    """Fit Stage 1 denoised global scaffold (default 500 kb) with unified 1/t loss.

    When ``cfg.stage1_restarts > 1``, screens ``cfg.stage1_restarts`` candidates
    (candidate 0 using ``cfg.init_mode``; remaining candidates using random
    initializations) for ``cfg.stage1_screen_epochs`` epochs, then polishes the
    lowest-MDS-loss candidate for the full ``cfg.stage1_epochs``.
    """
    dev = resolve_device(device)
    t0 = time.perf_counter()
    vb = stage1_data.valid_bins
    n_bins = int(vb.max()) + 1
    tnorm = _targets_unit_median(stage1_data.vals, cfg.alpha_stage1)

    t_r = torch.tensor(stage1_data.rows, dtype=torch.long, device=dev)
    t_c = torch.tensor(stage1_data.cols, dtype=torch.long, device=dev)
    t_t = torch.tensor(tnorm, dtype=torch.float32, device=dev)
    adj_mask, triple_mask = _adjacent_masks(vb, n_bins, dev)

    n_restarts = max(cfg.stage1_restarts, 1)
    screen_ep = (
        min(cfg.stage1_screen_epochs, cfg.stage1_epochs)
        if n_restarts > 1
        else cfg.stage1_epochs
    )

    best_pts: np.ndarray | None = None
    best_loss = float("inf")
    best_mds = float("inf")
    best_init: np.ndarray | None = None
    best_seed = cfg.seed

    for k in range(n_restarts):
        mode_k = cfg.init_mode if k == 0 else "random"
        seed_k = cfg.seed if k == 0 else cfg.seed + k * 101
        init_k = _scale_match_init(
            _init_coordinates(n_bins, mode_k, seed_k),
            stage1_data.rows,
            stage1_data.cols,
            tnorm,
            seed_k,
        )
        pts_k, loss_k, mds_k = _run_stage1_trial(
            init_k, t_r, t_c, t_t, adj_mask, triple_mask, cfg, dev, screen_ep, seed_k
        )
        if best_pts is None or mds_k < best_mds:
            best_pts, best_loss, best_mds = pts_k, loss_k, mds_k
            best_init, best_seed = init_k, seed_k

    if n_restarts > 1 and screen_ep < cfg.stage1_epochs and best_init is not None:
        best_pts, best_loss, best_mds = _run_stage1_trial(
            best_init,
            t_r,
            t_c,
            t_t,
            adj_mask,
            triple_mask,
            cfg,
            dev,
            cfg.stage1_epochs,
            best_seed,
        )

    assert best_pts is not None
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return StageResult(
        bins=vb.copy(),
        points=best_pts[vb].astype(np.float32),
        loss=best_loss,
        mds_loss=best_mds,
        elapsed_s=time.perf_counter() - t0,
        res_bp=stage1_data.res_bp,
    )


def fit_stage2_mid(
    stage2_data: ContactData,
    cfg: USADAConfig,
    device: str | torch.device = "auto",
    *,
    stage1_data: ContactData | None = None,
    stage1_result: StageResult | None = None,
    max_sep_mb: float | None = None,
) -> StageResult:
    """Fit Stage 2 (default 50 kb), optionally coupled to Stage 1 block centroids."""
    dev = resolve_device(device)
    t0 = time.perf_counter()
    vb = stage2_data.valid_bins
    n_bins = int(vb.max()) + 1
    cutoff_mb = cfg.stage2_max_sep_mb if max_sep_mb is None else max_sep_mb
    seps_mb = (stage2_data.cols - stage2_data.rows) * (stage2_data.res_bp / 1e6)

    use_coarse = (
        cfg.multiscale_coarse
        and stage1_data is not None
        and stage1_result is not None
        and cfg.coarse_weight > 0
    )

    coarse_pack = None
    if use_coarse:
        assert stage1_data is not None and stage1_result is not None
        factor = stage1_data.res_bp // stage2_data.res_bp
        n_blocks = int(max(stage1_data.valid_bins.max(), (n_bins - 1) // factor)) + 1
        block_of_vb = vb // factor
        blk_counts = np.bincount(block_of_vb, minlength=n_blocks).astype(np.float32)
        has_mid = blk_counts > 0
        seps_c_mb = (stage1_data.cols - stage1_data.rows) * (stage1_data.res_bp / 1e6)
        m_c = (
            has_mid[stage1_data.rows]
            & has_mid[stage1_data.cols]
            & (seps_c_mb >= cutoff_mb * cfg.coarse_min_sep_factor)
        )
        if int(m_c.sum()) < cfg.min_coarse_pairs:
            use_coarse = False

    if use_coarse:
        assert stage1_data is not None and stage1_result is not None
        m_mid = seps_mb <= cutoff_mb
        if not np.any(m_mid):
            m_mid = np.ones(len(stage2_data.rows), dtype=bool)
        tr_r, tr_c, tr_v = (
            stage2_data.rows[m_mid],
            stage2_data.cols[m_mid],
            stage2_data.vals[m_mid],
        )
        tnorm_mid = _targets_unit_median(tr_v, cfg.alpha_stage2)

        init_mid = _interp_stage_coords(
            stage1_result.bins,
            stage1_result.points,
            stage1_result.res_bp,
            n_bins,
            stage2_data.res_bp,
        )
        init_mid -= init_mid[vb].mean(axis=0, keepdims=True)
        init_pts = _scale_match_init(init_mid, tr_r, tr_c, tnorm_mid, cfg.seed)
        scale = float(
            np.linalg.norm(init_pts[vb])
            / max(float(np.linalg.norm(init_mid[vb])), 1e-8)
        )

        rc_u, cc_u, vc_u = (
            stage1_data.rows[m_c],
            stage1_data.cols[m_c],
            stage1_data.vals[m_c],
        )
        traw_c = np.power(np.maximum(vc_u, 1e-12), -2.0 * cfg.alpha_stage1).astype(
            np.float64
        )
        p1_full = np.zeros((n_blocks, 3), dtype=np.float64)
        p1_full[stage1_result.bins] = stage1_result.points.astype(np.float64) * scale
        dc_ref = np.sum((p1_full[rc_u] - p1_full[cc_u]) ** 2, axis=1)
        ok_c = (dc_ref > 1e-8) & (traw_c > 1e-8)
        sq_sc = float(np.median(dc_ref[ok_c] / traw_c[ok_c])) if np.any(ok_c) else 1.0

        coarse_pack = (
            torch.tensor(vb, dtype=torch.long, device=dev),
            torch.tensor(block_of_vb, dtype=torch.long, device=dev),
            torch.tensor(
                np.maximum(blk_counts, 1.0), dtype=torch.float32, device=dev
            ).unsqueeze(1),
            n_blocks,
            torch.tensor(rc_u, dtype=torch.long, device=dev),
            torch.tensor(cc_u, dtype=torch.long, device=dev),
            torch.tensor(
                (traw_c * sq_sc).astype(np.float32), dtype=torch.float32, device=dev
            ),
        )
    else:
        tr_r, tr_c, tr_v = stage2_data.rows, stage2_data.cols, stage2_data.vals
        tnorm_mid = _targets_unit_median(tr_v, cfg.alpha_stage2)
        init_pts = _scale_match_init(
            _init_coordinates(n_bins, cfg.init_mode, cfg.seed),
            tr_r,
            tr_c,
            tnorm_mid,
            cfg.seed,
        )

    _seed_everything(cfg.seed, dev)
    pts_param = torch.nn.Parameter(
        torch.tensor(init_pts, dtype=torch.float32, device=dev)
    )
    t_r = torch.tensor(tr_r, dtype=torch.long, device=dev)
    t_c = torch.tensor(tr_c, dtype=torch.long, device=dev)
    t_t = torch.tensor(tnorm_mid, dtype=torch.float32, device=dev)
    adj_mask, triple_mask = _adjacent_masks(vb, n_bins, dev)

    opt = torch.optim.Adam([pts_param], lr=cfg.peak_lr, betas=cfg.adam_betas, eps=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(cfg.stage2_epochs, 1), eta_min=cfg.min_lr
    )

    loss = mds = pts_param.new_zeros(())
    for _ in range(cfg.stage2_epochs):
        opt.zero_grad(set_to_none=True)
        pred_sq = torch.sum((pts_param[t_r] - pts_param[t_c]) ** 2, dim=1)
        mds = torch.mean(torch.abs(pred_sq - t_t) / (t_t + 1e-8))
        coarse_l = (
            _centroid_mds_loss(pts_param, *coarse_pack)
            if coarse_pack is not None
            else pts_param.new_zeros(())
        )
        reg = _polymer_reg(
            pts_param,
            adj_mask,
            triple_mask,
            fixed_bond=False,
            w_bond=cfg.w_dist_coarse,
            w_curv=cfg.w_curv_coarse,
        )
        loss = mds + cfg.coarse_weight * coarse_l + reg
        loss.backward()
        opt.step()
        sched.step()

    if dev.type == "cuda":
        torch.cuda.synchronize()
    return StageResult(
        bins=vb.copy(),
        points=pts_param.detach().cpu().numpy()[vb].astype(np.float32),
        loss=float(loss.detach().cpu()),
        mds_loss=float(mds.detach().cpu()),
        elapsed_s=time.perf_counter() - t0,
        res_bp=stage2_data.res_bp,
    )


def _sample_zero_contact_pairs(
    vb: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    tnorm: np.ndarray,
    min_sep: int,
    max_sep: int,
    quantile: float,
    n_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n_samples <= 0 or len(vb) < 2:
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float32),
        )
    n_bins = int(vb.max()) + 1
    sep = cols - rows
    q_by_sep = np.full(max_sep + 1, np.nan, dtype=np.float64)
    for d in range(min_sep, max_sep + 1):
        dm = sep == d
        if np.any(dm):
            q_by_sep[d] = float(np.quantile(tnorm[dm], quantile))
    valid_d = np.where(np.isfinite(q_by_sep))[0]
    if len(valid_d) == 0:
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float32),
        )
    q_by_sep = np.interp(np.arange(max_sep + 1), valid_d, q_by_sep[valid_d])

    m_band = (sep >= min_sep) & (sep <= max_sep)
    obs_keys = np.sort(
        rows[m_band].astype(np.int64) * n_bins + cols[m_band].astype(np.int64)
    )
    # Exclude low-mappability bins (< 25% of median local degree) from zero repulsion
    m_local = sep <= max(max_sep, 400)
    deg = np.zeros(n_bins, dtype=np.int64)
    np.add.at(deg, rows[m_local], 1)
    np.add.at(deg, cols[m_local], 1)
    med_deg = float(np.median(deg[vb]))
    sample_vb = vb[deg[vb] >= 0.25 * med_deg]
    if len(sample_vb) < 2:
        sample_vb = vb

    rng = np.random.default_rng(seed + 909)
    n_try = n_samples * 3
    bi = sample_vb[rng.integers(0, len(sample_vb) - 1, size=n_try)]
    bj = bi + rng.integers(min_sep, max_sep + 1, size=n_try)
    valid_mask = np.zeros(n_bins, dtype=bool)
    valid_mask[sample_vb] = True
    ok = (bj < n_bins) & valid_mask[np.minimum(bj, n_bins - 1)]
    bi, bj = bi[ok], bj[ok]
    if len(bi) == 0:
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float32),
        )
    keys = bi.astype(np.int64) * n_bins + bj.astype(np.int64)
    pos = np.searchsorted(obs_keys, keys)
    is_obs = (
        (pos < len(obs_keys)) & (obs_keys[np.minimum(pos, len(obs_keys) - 1)] == keys)
        if len(obs_keys)
        else np.zeros(len(keys), dtype=bool)
    )
    bi, bj = bi[~is_obs][:n_samples], bj[~is_obs][:n_samples]
    return (
        bi.astype(np.int64),
        bj.astype(np.int64),
        q_by_sep[bj - bi].astype(np.float32),
    )


def _sample_stratified_pairs(
    bins: np.ndarray, min_sep: int, mid_max_sep: int, n_samples: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(bins) < 2 or n_samples <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    rng = np.random.default_rng(seed + 42)
    n_b = len(bins)
    if n_b <= 2_500:
        bi, bj = np.triu_indices(n_b, k=1)
        db = bins[bj] - bins[bi]
        idx_mid = np.where((db >= min_sep) & (db <= mid_max_sep))[0]
        idx_far = np.where(db > mid_max_sep)[0]
        picks = []
        if len(idx_mid) > 0:
            n_mid = n_samples // 2 if len(idx_far) > 0 else n_samples
            picks.append(
                rng.choice(idx_mid, size=min(n_mid, len(idx_mid)), replace=False)
            )
        if len(idx_far) > 0:
            n_far = n_samples // 2 if len(idx_mid) > 0 else n_samples
            picks.append(
                rng.choice(idx_far, size=min(n_far, len(idx_far)), replace=False)
            )
        if not picks:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        pick = np.concatenate(picks)
        return bins[bi[pick]].astype(np.int64), bins[bj[pick]].astype(np.int64)

    # O(n_samples) rejection-free sampling for large bin counts (e.g. <= 25 kb Stage 2)
    n_draw = max(n_samples * 4, 200_000)
    i1 = rng.integers(0, n_b, size=n_draw)
    i2 = rng.integers(0, n_b, size=n_draw)
    lo = np.minimum(i1, i2)
    hi = np.maximum(i1, i2)
    db = bins[hi] - bins[lo]
    m_mid = (db >= min_sep) & (db <= mid_max_sep)
    m_far = db > mid_max_sep
    half = n_samples // 2
    sel_mid = np.flatnonzero(m_mid)[: (half if np.any(m_far) else n_samples)]
    sel_far = np.flatnonzero(m_far)[: (n_samples - len(sel_mid))]
    sel = np.concatenate([sel_mid, sel_far])
    if len(sel) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    return bins[lo[sel]].astype(np.int64), bins[hi[sel]].astype(np.int64)


def fit_stage3_fine(
    stage3_data: ContactData,
    stage2_result: StageResult,
    cfg: USADAConfig,
    device: str | torch.device = "auto",
    *,
    stage2_data: ContactData | None = None,
    stage1_data: ContactData | None = None,
    max_sep_mb: float | None = None,
) -> StageResult:
    """Fit Stage 3 (default 5 kb) with unweighted 1/t + Stage 2 centroid coupling."""
    dev = resolve_device(device)
    t0 = time.perf_counter()
    vb = stage3_data.valid_bins
    n_bins = int(vb.max()) + 1
    rows, cols, vals = stage3_data.rows, stage3_data.cols, stage3_data.vals
    seps = cols - rows
    cutoff_mb = cfg.stage3_max_sep_mb if max_sep_mb is None else max_sep_mb
    max_sep_bins = max(1, int(round(cutoff_mb * 1e6 / stage3_data.res_bp)) - 1)

    tnorm = _targets_unit_bond(
        rows,
        cols,
        vals,
        cfg.alpha_stage3,
        snr_bg_boost=cfg.stage3_snr_alpha_bg_boost,
        snr_oe_boost=cfg.stage3_snr_alpha_oe_boost,
        raw_vals=stage3_data.raw_vals,
    )

    # Territory-matched upsampling from Stage 2
    init_fine = _interp_stage_coords(
        stage2_result.bins,
        stage2_result.points,
        stage2_result.res_bp,
        n_bins,
        stage3_data.res_bp,
    )
    init_fine -= init_fine[vb].mean(axis=0, keepdims=True)
    min_scale_bins = max(
        1, int(round(0.25 * cutoff_mb * 1e6 / stage3_data.res_bp))
    )
    m_scale = (seps >= min_scale_bins) & (seps <= max_sep_bins)
    if not np.any(m_scale):
        m_scale = seps >= 1
    n_ms = int(m_scale.sum())
    if n_ms > 10_000:
        idx_s = np.linspace(0, n_ms - 1, 10_000, dtype=np.int64)
        r_s, c_s, t_s = (
            rows[m_scale][idx_s],
            cols[m_scale][idx_s],
            tnorm[m_scale][idx_s],
        )
    else:
        r_s, c_s, t_s = rows[m_scale], cols[m_scale], tnorm[m_scale]
    d_init = np.linalg.norm(init_fine[r_s] - init_fine[c_s], axis=1)
    d_targ = np.sqrt(np.maximum(t_s, 1e-12))
    scale = float(np.median(d_targ) / max(float(np.median(d_init)), 1e-8))
    init_pts = (init_fine * scale).astype(np.float32)

    m_fit = (seps >= 1) & (seps <= max_sep_bins)
    if not np.any(m_fit):
        m_fit = seps >= 1
    rows_m, cols_m, vals_m, tnorm_m = (
        rows[m_fit],
        cols[m_fit],
        vals[m_fit],
        tnorm[m_fit],
    )
    if cfg.stage3_contact_power > 0 or cfg.stage3_sep_power > 0:
        w_m64 = np.ones(len(vals_m), dtype=np.float64)
        if cfg.stage3_contact_power > 0:
            w_m64 *= np.power(
                np.maximum(vals_m.astype(np.float64), 1e-12), cfg.stage3_contact_power
            )
        if cfg.stage3_sep_power > 0:
            seps_m = np.maximum((cols_m - rows_m).astype(np.float64), 1.0)
            w_m64 *= np.power(seps_m, -cfg.stage3_sep_power)
        w_m: np.ndarray | None = (w_m64 / max(float(np.mean(w_m64)), 1e-12)).astype(
            np.float32
        )
    else:
        w_m = None

    ni, nj, d_min_sq = _sample_zero_contact_pairs(
        vb,
        rows,
        cols,
        tnorm,
        cfg.stage3_insul_min_sep,
        cfg.stage3_insul_max_sep,
        cfg.stage3_insul_quantile,
        cfg.stage3_n_neg if cfg.stage3_w_insul > 0 else 0,
        cfg.seed,
    )

    _seed_everything(cfg.seed, dev)
    pts_param = torch.nn.Parameter(
        torch.tensor(init_pts, dtype=torch.float32, device=dev)
    )
    t_r = torch.tensor(rows_m, dtype=torch.long, device=dev)
    t_c = torch.tensor(cols_m, dtype=torch.long, device=dev)
    t_t = torch.tensor(tnorm_m, dtype=torch.float32, device=dev)
    t_w = (
        torch.tensor(w_m, dtype=torch.float32, device=dev) if w_m is not None else None
    )
    t_ni = torch.tensor(ni, dtype=torch.long, device=dev)
    t_nj = torch.tensor(nj, dtype=torch.long, device=dev)
    t_dmin = torch.tensor(d_min_sq, dtype=torch.float32, device=dev)
    adj_mask, triple_mask = _adjacent_masks(vb, n_bins, dev)
    gap_bridge = _small_gap_bridge_tensors(vb, dev, max_gap=10)

    # Stage 2 (50 kb) block-centroid coupling
    factor_s2 = stage2_result.res_bp // stage3_data.res_bp
    max_s2_bin = max(int(stage2_result.bins.max()), (n_bins - 1) // factor_s2)
    if stage2_data is not None and len(stage2_data.valid_bins) > 0:
        max_s2_bin = max(max_s2_bin, int(stage2_data.valid_bins.max()))
    n_b2 = max_s2_bin + 1
    b2_of_vb = vb // factor_s2
    cnt2 = np.bincount(b2_of_vb, minlength=n_b2).astype(np.float32)
    has2 = cnt2 > 0
    t_vb = torch.tensor(vb, dtype=torch.long, device=dev)
    t_b2 = torch.tensor(b2_of_vb, dtype=torch.long, device=dev)
    t_cnt2 = torch.tensor(
        np.maximum(cnt2, 1.0), dtype=torch.float32, device=dev
    ).unsqueeze(1)

    c2_pack = None
    c1_pack = None
    if cfg.stage3_w_couple > 0:
        if cfg.stage3_coupling == "centroid_contacts" and stage2_data is not None:
            seps2_mb = (stage2_data.cols - stage2_data.rows) * (
                stage2_data.res_bp / 1e6
            )
            m2 = (
                has2[stage2_data.rows]
                & has2[stage2_data.cols]
                & (seps2_mb >= cutoff_mb * 0.8)
                & (seps2_mb <= cfg.stage2_max_sep_mb)
            )
            if int(m2.sum()) >= 20:
                r2_u, c2_u, v2_u = (
                    stage2_data.rows[m2],
                    stage2_data.cols[m2],
                    stage2_data.vals[m2],
                )
                if len(r2_u) > 150_000:
                    idx = np.random.default_rng(cfg.seed + 11).choice(
                        len(r2_u), 150_000, replace=False
                    )
                    r2_u, c2_u, v2_u = r2_u[idx], c2_u[idx], v2_u[idx]
                traw2 = np.power(np.maximum(v2_u, 1e-12), -2.0 * cfg.alpha_stage2)
                with torch.no_grad():
                    c2_0 = torch.zeros((n_b2, 3), dtype=torch.float32, device=dev)
                    c2_0.index_add_(0, t_b2, pts_param[t_vb])
                    c2_0_np = (c2_0 / t_cnt2).cpu().numpy()
                d2_sq = np.sum((c2_0_np[r2_u] - c2_0_np[c2_u]) ** 2, axis=1)
                ok2 = (d2_sq > 1e-8) & (traw2 > 1e-8)
                sc2 = float(np.median(d2_sq[ok2] / traw2[ok2])) if np.any(ok2) else 1.0
                c2_pack = (
                    t_vb,
                    t_b2,
                    t_cnt2,
                    n_b2,
                    torch.tensor(r2_u, dtype=torch.long, device=dev),
                    torch.tensor(c2_u, dtype=torch.long, device=dev),
                    torch.tensor(
                        (traw2 * sc2).astype(np.float32),
                        dtype=torch.float32,
                        device=dev,
                    ),
                )
            if stage1_data is not None:
                factor_s1 = stage1_data.res_bp // stage3_data.res_bp
                n_b1 = (
                    int(max(stage1_data.valid_bins.max(), (n_bins - 1) // factor_s1))
                    + 1
                )
                b1_of_vb = vb // factor_s1
                cnt1 = np.bincount(b1_of_vb, minlength=n_b1).astype(np.float32)
                has1 = cnt1 > 0
                seps1_mb = (stage1_data.cols - stage1_data.rows) * (
                    stage1_data.res_bp / 1e6
                )
                m1 = (
                    has1[stage1_data.rows]
                    & has1[stage1_data.cols]
                    & (seps1_mb >= cfg.stage2_max_sep_mb * cfg.coarse_min_sep_factor)
                )
                if int(m1.sum()) >= cfg.min_coarse_pairs:
                    r1_u, c1_u, v1_u = (
                        stage1_data.rows[m1],
                        stage1_data.cols[m1],
                        stage1_data.vals[m1],
                    )
                    traw1 = np.power(np.maximum(v1_u, 1e-12), -2.0 * cfg.alpha_stage1)
                    t_b1 = torch.tensor(b1_of_vb, dtype=torch.long, device=dev)
                    t_cnt1 = torch.tensor(
                        np.maximum(cnt1, 1.0), dtype=torch.float32, device=dev
                    ).unsqueeze(1)
                    with torch.no_grad():
                        c1_0 = torch.zeros((n_b1, 3), dtype=torch.float32, device=dev)
                        c1_0.index_add_(0, t_b1, pts_param[t_vb])
                        c1_0_np = (c1_0 / t_cnt1).cpu().numpy()
                    d1_sq = np.sum((c1_0_np[r1_u] - c1_0_np[c1_u]) ** 2, axis=1)
                    ok1 = (d1_sq > 1e-8) & (traw1 > 1e-8)
                    sc1 = (
                        float(np.median(d1_sq[ok1] / traw1[ok1]))
                        if np.any(ok1)
                        else 1.0
                    )
                    c1_pack = (
                        t_vb,
                        t_b1,
                        t_cnt1,
                        n_b1,
                        torch.tensor(r1_u, dtype=torch.long, device=dev),
                        torch.tensor(c1_u, dtype=torch.long, device=dev),
                        torch.tensor(
                            (traw1 * sc1).astype(np.float32),
                            dtype=torch.float32,
                            device=dev,
                        ),
                    )
        else:
            # Default: stratified Stage 2 (50 kb) block-centroid distance anchoring
            min_s2_bins = max(1, int(round(cutoff_mb * 1e6 / stage2_result.res_bp)))
            mid_max_s2_bins = max(
                min_s2_bins + 1,
                int(round(cfg.stage3_anchor_mid_max_mb * 1e6 / stage2_result.res_bp)),
            )
            r2_u, c2_u = _sample_stratified_pairs(
                np.flatnonzero(has2),
                min_s2_bins,
                mid_max_s2_bins,
                cfg.stage3_n_anchors,
                cfg.seed,
            )
            if len(r2_u) > 0:
                t_r2 = torch.tensor(r2_u, dtype=torch.long, device=dev)
                t_c2 = torch.tensor(c2_u, dtype=torch.long, device=dev)
                with torch.no_grad():
                    c2_0 = torch.zeros((n_b2, 3), dtype=torch.float32, device=dev)
                    c2_0.index_add_(0, t_b2, pts_param[t_vb])
                    c2_0 = c2_0 / t_cnt2
                    d2_ref = torch.sum((c2_0[t_r2] - c2_0[t_c2]) ** 2, dim=1)
                c2_pack = (t_vb, t_b2, t_cnt2, n_b2, t_r2, t_c2, d2_ref)

    def eval_total() -> tuple[torch.Tensor, torch.Tensor]:
        pred_sq = torch.sum((pts_param[t_r] - pts_param[t_c]) ** 2, dim=1)
        rel = torch.abs(pred_sq - t_t) / (torch.abs(t_t) + 1e-8)
        l_mds = torch.mean(t_w * rel) if t_w is not None else torch.mean(rel)
        l_ins = (
            torch.mean(
                torch.relu(
                    (
                        t_dmin
                        - torch.sum((pts_param[t_ni] - pts_param[t_nj]) ** 2, dim=1)
                    )
                    / (t_dmin + 1e-6)
                )
            )
            if len(t_ni) > 0 and cfg.stage3_w_insul > 0
            else pts_param.new_zeros(())
        )
        l_couple = pts_param.new_zeros(())
        if c2_pack is not None:
            l_couple = _centroid_mds_loss(pts_param, *c2_pack)
            if c1_pack is not None:
                l_couple = l_couple + cfg.coarse_weight * _centroid_mds_loss(
                    pts_param, *c1_pack
                )
        reg = _polymer_reg(
            pts_param,
            adj_mask,
            triple_mask,
            fixed_bond=True,
            w_bond=cfg.stage3_w_bond,
            w_curv=cfg.stage3_w_curv_fine,
            gap_bridge=gap_bridge,
        )
        total = (
            l_mds + cfg.stage3_w_insul * l_ins + cfg.stage3_w_couple * l_couple + reg
        )
        return total, l_mds

    closures = 0
    if cfg.stage3_optimizer == "adam_cosine":
        opt = torch.optim.Adam(
            [pts_param], lr=cfg.stage3_peak_lr, betas=cfg.adam_betas, eps=1e-8
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(cfg.stage3_epochs, 1), eta_min=cfg.min_lr
        )
        for _ in range(cfg.stage3_epochs):
            opt.zero_grad(set_to_none=True)
            tot, _ = eval_total()
            tot.backward()
            opt.step()
            sched.step()
            closures += 1
    else:
        if cfg.stage3_lbfgs_warmup_steps > 0:
            opt_a = torch.optim.Adam(
                [pts_param], lr=cfg.stage3_peak_lr, betas=cfg.adam_betas, eps=1e-8
            )
            for _ in range(cfg.stage3_lbfgs_warmup_steps):
                opt_a.zero_grad(set_to_none=True)
                tot, _ = eval_total()
                tot.backward()
                opt_a.step()
        if cfg.stage3_lbfgs_max_iter > 0:
            opt_l = torch.optim.LBFGS(
                [pts_param],
                lr=1.0,
                max_iter=cfg.stage3_lbfgs_max_iter,
                history_size=cfg.stage3_lbfgs_history,
                line_search_fn="strong_wolfe",
            )

            def closure() -> torch.Tensor:
                nonlocal closures
                closures += 1
                opt_l.zero_grad(set_to_none=True)
                tot, _ = eval_total()
                tot.backward()
                return tot

            opt_l.step(closure)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    with torch.no_grad():
        tot_f, mds_f = eval_total()
        pts_np = pts_param.detach().cpu().numpy()[vb].astype(np.float32)

    return StageResult(
        bins=vb.copy(),
        points=pts_np,
        loss=float(tot_f.detach().cpu()),
        mds_loss=float(mds_f.detach().cpu()),
        elapsed_s=time.perf_counter() - t0,
        res_bp=stage3_data.res_bp,
        closures=closures,
    )


class USADASolver:
    """High-level 3-stage (500 kb -> 50 kb -> 5 kb) USADA reconstruction driver."""

    def __init__(self, config: USADAConfig | None = None) -> None:
        self.config = config or USADAConfig()

    def reconstruct_from_contacts(
        self,
        stage2_data: ContactData,
        stage3_data: ContactData,
        *,
        stage1_data: ContactData | None = None,
        stage2_max_sep_mb: float | None = None,
        stage3_max_sep_mb: float | None = None,
        device: str | torch.device = "auto",
    ) -> ReconstructionResult:
        """Run Stage 1 (optional) -> Stage 2 -> Stage 3 from loaded ContactData."""
        dev = resolve_device(device)
        s2_cut = (
            self.config.stage2_max_sep_mb
            if stage2_max_sep_mb is None
            else stage2_max_sep_mb
        )
        s3_cut = (
            self.config.stage3_max_sep_mb
            if stage3_max_sep_mb is None
            else stage3_max_sep_mb
        )
        stage1: StageResult | None = None
        if self.config.multiscale_coarse and stage1_data is not None:
            stage1 = fit_stage1_coarse(stage1_data, self.config, dev)
        stage2 = fit_stage2_mid(
            stage2_data,
            self.config,
            dev,
            stage1_data=stage1_data,
            stage1_result=stage1,
            max_sep_mb=s2_cut,
        )
        stage3 = fit_stage3_fine(
            stage3_data,
            stage2,
            self.config,
            dev,
            stage2_data=stage2_data,
            stage1_data=stage1_data,
            max_sep_mb=s3_cut,
        )
        return ReconstructionResult(
            stage1=stage1,
            stage2=stage2,
            stage3=stage3,
            config=self.config,
            stage2_cutoff_mb=s2_cut,
            stage3_cutoff_mb=s3_cut,
        )

    def reconstruct(
        self,
        mcool_path: str | Path,
        chrom: str,
        *,
        device: str | torch.device = "auto",
    ) -> ReconstructionResult:
        """Load contacts from an .mcool file and run full 3-stage USADA."""
        cfg = self.config
        s2_cut = cfg.stage2_max_sep_mb
        s3_cut = cfg.stage3_max_sep_mb
        if cfg.auto_snr_cutoffs:
            s2_cut = estimate_snr_cutoff_mb(
                mcool_path, chrom, cfg.stage2_res_bp, cfg.stage2_min_snr, cfg.balancing
            )
            s3_cut = estimate_snr_cutoff_mb(
                mcool_path, chrom, cfg.stage3_res_bp, cfg.stage3_min_snr, cfg.balancing
            )
        stage1_data = (
            load_cooler_contacts(mcool_path, chrom, cfg.stage1_res_bp, cfg.balancing)
            if cfg.multiscale_coarse
            else None
        )
        stage2_data = load_cooler_contacts(
            mcool_path, chrom, cfg.stage2_res_bp, cfg.balancing
        )
        stage3_data = load_cooler_contacts(
            mcool_path, chrom, cfg.stage3_res_bp, cfg.balancing
        )
        return self.reconstruct_from_contacts(
            stage2_data,
            stage3_data,
            stage1_data=stage1_data,
            stage2_max_sep_mb=s2_cut,
            stage3_max_sep_mb=s3_cut,
            device=device,
        )
