"""match.py — pair-matching helpers for the stitcher.

Two layers:

  Coarse overlap detection (used by auto_grid_coords to learn the
  per-axis tile step from filenames + content):
    _detect_pair_overlap_features, _detect_pair_overlap,
    _orb_pair_offset, _phase_corr_pair, _quick_stitch_pair,
    _seam_artifact_score, _chalk_continuity_score,
    _detect_overlap_via_seam_min, _preprocess_for_alignment.

  Per-pair refinement (used by refine_per_tile_positions to align
  every adjacent pair sub-pixel-precisely):
    _orb_refine_pair_offset, _refine_pair_offset,
    _phase_corr_correction (multi-peak FFT phase correlation),
    _edge_phase_corr_correction, _measure_pair_patches,
    _ncc_grid, _peak_with_subpixel, _detect_blobs, _hough_translation.

All functions take pre-loaded numpy arrays (grayscale or RGB) and
return offsets / shifts in pixel units. cv2 is imported lazily
inside each function so the module loads fast without OpenCV
initialised.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from PIL.Image import Resampling
from scipy.ndimage import gaussian_filter, maximum_filter

LANCZOS = Resampling.LANCZOS


def _detect_pair_overlap_features(
    path_a: Path, path_b: Path, axis: int, scale: int = 8,
) -> tuple[int, int, float] | None:
    """Initial-overlap detection by wood-cell constellation matching.
    Counter-intuitive vs the strip-NCC approach: we don't *know* the
    overlap yet, so the relevant strip is unknown -- but every cell is a
    'star' that should land at the same physical position when seen from
    either tile, and the histogram of all (a - b) pairwise differences
    peaks at exactly that position regardless of where the overlap
    actually is. NCC's failure mode (uniform overlap content, vignette
    correlation tricking small-overlap matches) is bypassed entirely.

    axis=0: returns (overlap_x, drift_y, confidence). axis=1: returns
    (overlap_y, drift_x, confidence). None on tile-size mismatch or
    too-few features."""
    with Image.open(path_a) as ima, Image.open(path_b) as imb:
        if ima.size != imb.size:
            return None
        wa, ha = ima.size
        sa = (max(1, wa // scale), max(1, ha // scale))
        a = np.asarray(ima.convert("L").resize(sa, LANCZOS), dtype=np.float32)
        b = np.asarray(imb.convert("L").resize(sa, LANCZOS), dtype=np.float32)
    h, w = a.shape

    # Restrict feature detection to the half of each tile that could
    # plausibly contain shared content (60% of the tile). Pad inward from
    # the tile-edge by EDGE_PAD pixels so JPEG block-boundary artifacts
    # at the tile's actual edge can't masquerade as wood-cell blobs and
    # vote consistently for a near-zero-overlap (== full-tile-step) peak.
    EDGE_PAD = 12
    if axis == 0:
        a_x_start = int(w * 0.40)
        a_x_end = max(a_x_start + 1, w - EDGE_PAD)
        b_x_end = int(w * 0.60)
        b_x_start = min(EDGE_PAD, b_x_end - 1)
        a_strip = a[:, a_x_start:a_x_end]
        b_strip = b[:, b_x_start:b_x_end]
        a_off = np.array([a_x_start, 0], dtype=np.float32)
        b_off = np.array([b_x_start, 0], dtype=np.float32)
    else:
        a_y_start = int(h * 0.40)
        a_y_end = max(a_y_start + 1, h - EDGE_PAD)
        b_y_end = int(h * 0.60)
        b_y_start = min(EDGE_PAD, b_y_end - 1)
        a_strip = a[a_y_start:a_y_end, :]
        b_strip = b[b_y_start:b_y_end, :]
        a_off = np.array([0, a_y_start], dtype=np.float32)
        b_off = np.array([0, b_y_start], dtype=np.float32)

    pts_a_strip = _detect_blobs(a_strip, max_count=400)
    pts_b_strip = _detect_blobs(b_strip, max_count=400)
    if len(pts_a_strip) < 6 or len(pts_b_strip) < 6:
        return None
    pts_a = pts_a_strip + a_off
    pts_b = pts_b_strip + b_off

    # Search range: (a - b) peak at expected (Tx, Ty) in tile-local coords.
    # h-pair: Tx ~ tile_w * (1 - overlap_pct) ranges from 0.40*w to 0.99*w;
    #         centre on 0.80*w (= ~20% overlap, the microscopy convention),
    #         half-range 0.30*w. Ty drift small (~5%h).
    # The expected_dx==0.80*w doubles as a Hough prior: the histogram is
    # multiplied by a Gaussian centred there, which suppresses spurious
    # peaks from density-biased random pairs at extreme overlaps.
    if axis == 0:
        ex_dx = w * 0.80; ex_dy = 0.0
        radius = max(20, int(w * 0.30))
    else:
        ex_dx = 0.0; ex_dy = h * 0.80
        radius = max(20, int(h * 0.30))

    dx, dy, votes = _hough_translation(
        pts_a, pts_b,
        expected_dx=ex_dx, expected_dy=ex_dy,
        search_radius=float(radius), bin_size=1.0,
        prior_sigma=float(radius) * 0.5,   # Gaussian prior, σ = ½ search radius
    )
    # Heuristic: need at least 6 cells voting for the same offset to
    # consider this a real detection. Random pairings are spread across
    # the histogram so even a modest peak above noise is significant.
    if votes < 6:
        return None

    # Convert (a - b) peak (= positive A->B canvas offset Tx) to the
    # caller's (overlap, drift) convention.
    if axis == 0:
        overlap = w - int(round(dx))
        drift = int(round(dy))
        if overlap < int(w * 0.005) or overlap > int(w * 0.65):
            return None
    else:
        overlap = h - int(round(dy))
        drift = int(round(dx))
        if overlap < int(h * 0.005) or overlap > int(h * 0.65):
            return None

    confidence = min(1.0, votes / float(min(len(pts_a), len(pts_b))))
    return overlap * scale, drift * scale, confidence


def _detect_pair_overlap(
    path_a: Path, path_b: Path, axis: int, scale: int = 8
) -> tuple[int, int, float] | None:
    """NCC search for the overlap & perpendicular drift between two adjacent
    tiles. axis=0: a=left, b=right -> returns (overlap_x, drift_y, ncc).
    axis=1: a=upper, b=lower -> returns (overlap_y, drift_x, ncc). Returns
    None if tile sizes differ. Search range 1%-60% of tile dim catches small
    overlaps too (e.g. GigaMacro at 3-4% would be missed by a 5% lower bound)."""
    with Image.open(path_a) as ima, Image.open(path_b) as imb:
        if ima.size != imb.size:
            return None
        wa, ha = ima.size
        sa = (max(1, wa // scale), max(1, ha // scale))
        a = np.asarray(ima.convert("L").resize(sa, LANCZOS), dtype=np.float32)
        b = np.asarray(imb.convert("L").resize(sa, LANCZOS), dtype=np.float32)
    h, w = a.shape

    def ncc(sx: np.ndarray, sy: np.ndarray) -> float:
        sxz = sx - sx.mean()
        syz = sy - sy.mean()
        denom = float(np.sqrt((sxz * sxz).sum() * (syz * syz).sum()))
        return float((sxz * syz).sum() / denom) if denom > 1e-9 else 0.0

    best_q = -1.0; best_overlap = 0; best_drift = 0
    if axis == 0:
        ow_min = max(4, int(w * 0.01))
        ow_max = max(ow_min + 1, int(w * 0.60))
        ow_step = max(1, w // 80)
        drift_max = max(2, int(h * 0.30))
        drift_step = max(1, h // 60)
        for ow in range(ow_min, ow_max, ow_step):
            for dy in range(-drift_max, drift_max + 1, drift_step):
                if dy >= 0:
                    sx = a[dy:, -ow:]; sy = b[: h - dy, :ow]
                else:
                    sx = a[: h + dy, -ow:]; sy = b[-dy:, :ow]
                if sx.shape != sy.shape or sx.size < 64:
                    continue
                q = ncc(sx, sy)
                if q > best_q:
                    best_q = q; best_overlap = ow; best_drift = dy
    else:
        ow_min = max(4, int(h * 0.01))
        ow_max = max(ow_min + 1, int(h * 0.60))
        ow_step = max(1, h // 80)
        drift_max = max(2, int(w * 0.30))
        drift_step = max(1, w // 60)
        for ow in range(ow_min, ow_max, ow_step):
            for dx in range(-drift_max, drift_max + 1, drift_step):
                if dx >= 0:
                    sx = a[-ow:, dx:]; sy = b[:ow, : w - dx]
                else:
                    sx = a[-ow:, : w + dx]; sy = b[:ow, -dx:]
                if sx.shape != sy.shape or sx.size < 64:
                    continue
                q = ncc(sx, sy)
                if q > best_q:
                    best_q = q; best_overlap = ow; best_drift = dx
    return best_overlap * scale, best_drift * scale, best_q


# ---------- ORB feature matching (gold-standard descriptor-based) ----------

def _orb_pair_offset(
    path_a: Path, path_b: Path, axis: int, scale: int = 4,
) -> tuple[int, int, float] | None:
    """ORB feature detection + descriptor matching + median-of-inliers
    translation. The professional stitcher's primary tool: rotation-,
    scale-, and brightness-invariant, with binary descriptors that
    discriminate well even on low-texture data. Returns
    (overlap_full_px, drift_full_px, confidence) where confidence is
    the inlier fraction in [0, 1]. Returns None if cv2 isn't available
    or too few matches."""
    try:
        import cv2  # type: ignore
    except ImportError:
        return None
    with Image.open(path_a) as ima, Image.open(path_b) as imb:
        if ima.size != imb.size:
            return None
        wa, ha = ima.size
        sa = (max(1, wa // scale), max(1, ha // scale))
        a = np.asarray(ima.convert("L").resize(sa, LANCZOS), dtype=np.uint8)
        b = np.asarray(imb.convert("L").resize(sa, LANCZOS), dtype=np.uint8)
    h, w = a.shape

    # Apply preprocessing to amplify structure on low-texture data;
    # ORB still works on the float-then-cast image since detectAndCompute
    # only cares about local-extrema patterns, not absolute pixel values.
    a_pp = _preprocess_for_alignment(a.astype(np.float32))
    b_pp = _preprocess_for_alignment(b.astype(np.float32))
    a_u8 = np.clip((a_pp - a_pp.min()) / (float(np.ptp(a_pp)) + 1e-6) * 255, 0, 255).astype(np.uint8)
    b_u8 = np.clip((b_pp - b_pp.min()) / (float(np.ptp(b_pp)) + 1e-6) * 255, 0, 255).astype(np.uint8)

    # Feature mask: exclude only very bright pixels (chalk reference
    # lines, reflections). Dark-pixel exclusion (cracks/holes) and the
    # erosion buffer were tried but regressed alignment on this data --
    # dark crack pixels actually contribute useful matchable structure
    # via their EDGES, and the erosion buffer cost too many wood-cell
    # features. Sticking with the user-confirmed-good chalk-only mask.
    feat_mask_a = (a < 200).astype(np.uint8) * 255
    feat_mask_b = (b < 200).astype(np.uint8) * 255

    orb = cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=6, edgeThreshold=8, fastThreshold=10)
    kp_a, des_a = orb.detectAndCompute(a_u8, feat_mask_a)
    kp_b, des_b = orb.detectAndCompute(b_u8, feat_mask_b)
    if des_a is None or des_b is None or len(des_a) < 10 or len(des_b) < 10:
        return None

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des_a, des_b)
    if len(matches) < 10:
        return None
    matches = sorted(matches, key=lambda m: m.distance)[:300]

    # Translation candidates: pts_a - pts_b for each match
    pts_a = np.array([kp_a[m.queryIdx].pt for m in matches], dtype=np.float32)
    pts_b = np.array([kp_b[m.trainIdx].pt for m in matches], dtype=np.float32)
    diffs = pts_a - pts_b

    # RANSAC-style: histogram peak in 2D translation space, with bin
    # size matched to ORB's typical sub-pixel accuracy (~1 px).
    bin_size = 2.0
    if axis == 0:
        # h-pair: peak should be at large positive dx, small dy
        x_lo, x_hi = w * 0.40, w * 0.99
        y_lo, y_hi = -h * 0.30, h * 0.30
    else:
        x_lo, x_hi = -w * 0.30, w * 0.30
        y_lo, y_hi = h * 0.40, h * 0.99
    in_range = (
        (diffs[:, 0] > x_lo) & (diffs[:, 0] < x_hi)
        & (diffs[:, 1] > y_lo) & (diffs[:, 1] < y_hi)
    )
    in_diffs = diffs[in_range]
    if len(in_diffs) < 6:
        return None
    nbins_x = max(8, int((x_hi - x_lo) / bin_size))
    nbins_y = max(8, int((y_hi - y_lo) / bin_size))
    hist, x_edges, y_edges = np.histogram2d(
        in_diffs[:, 0], in_diffs[:, 1],
        bins=[nbins_x, nbins_y],
        range=[[x_lo, x_hi], [y_lo, y_hi]],
    )
    smoothed = gaussian_filter(hist, sigma=1.5)
    ix, iy = np.unravel_index(int(np.argmax(smoothed)), smoothed.shape)
    peak_dx = (x_edges[ix] + x_edges[ix + 1]) / 2
    peak_dy = (y_edges[iy] + y_edges[iy + 1]) / 2

    # Refine: median of in-bin inliers
    radius = 4 * bin_size
    near = in_diffs[
        (np.abs(in_diffs[:, 0] - peak_dx) < radius)
        & (np.abs(in_diffs[:, 1] - peak_dy) < radius)
    ]
    if len(near) < 4:
        return None
    final_dx = float(np.median(near[:, 0]))
    final_dy = float(np.median(near[:, 1]))
    inliers = len(near)

    if axis == 0:
        overlap = int(round((w - final_dx) * scale))
        drift = int(round(final_dy * scale))
        if overlap < int(w * scale * 0.005) or overlap > int(w * scale * 0.65):
            return None
    else:
        overlap = int(round((h - final_dy) * scale))
        drift = int(round(final_dx * scale))
        if overlap < int(h * scale * 0.005) or overlap > int(h * scale * 0.65):
            return None

    confidence = min(1.0, inliers / 30.0)  # 30+ inliers = max confidence
    return overlap, drift, confidence


# ---------- pre-processing for alignment ------------------------------------

def _preprocess_for_alignment(img: np.ndarray, hp_sigma: float = 25.0) -> np.ndarray:
    """Bandpass + local contrast normalisation to amplify the alignment
    signal in low-texture regions. Three sequential effects:

      1. Subtract a heavy gaussian (sigma=hp_sigma) -- this kills the
         vignette gradient that otherwise dominates the raw pixel values
         and confuses every alignment metric (NCC peaks on edge bands,
         phase-corr DC blob, blob-detect picks up vignette gradient as
         "blobs along the boundary").
      2. Light smoothing (sigma=1) -- suppresses JPEG-block-boundary
         artifacts and pixel-grain noise.
      3. Divide by local std -- equalises the discriminative power of
         uniform-sapwood regions vs. dense-pore regions. After this step
         a *uniform-looking* overlap region produces alignment signal
         comparable to a textured one.

    This is essentially what Fiji does inside its stitching plugin --
    the output 'normalised' image is what NCC / phase-corr / blob match
    should operate on, NOT the raw pixel data."""
    img_f = img.astype(np.float32)
    low = gaussian_filter(img_f, sigma=hp_sigma)
    hp = img_f - low
    smoothed = gaussian_filter(hp, sigma=1.0)
    local_mean = gaussian_filter(smoothed, sigma=hp_sigma)
    local_var = gaussian_filter(smoothed * smoothed, sigma=hp_sigma) - local_mean * local_mean
    local_std = np.sqrt(np.maximum(local_var, 1e-6))
    return smoothed / (local_std + 1.0)


# ---------- phase-correlation pair matcher (gold-standard FFT) --------------

def _phase_corr_pair(
    path_a: Path, path_b: Path, axis: int, scale: int = 4,
) -> tuple[int, int, float] | None:
    """Estimate the (overlap, drift) between adjacent tiles via skimage's
    phase_cross_correlation -- the same FFT-based registration Fiji uses
    internally. Robust to brightness shifts, JPEG noise, and works on
    low-texture data where strip-NCC fails. Returns (overlap_full_px,
    drift_full_px, quality) where quality is 1 - normalised_error so
    larger is better. None if scikit-image isn't importable."""
    try:
        from skimage.registration import phase_cross_correlation  # type: ignore
    except ImportError:
        return None
    with Image.open(path_a) as ima, Image.open(path_b) as imb:
        if ima.size != imb.size:
            return None
        wa, ha = ima.size
        sa = (max(1, wa // scale), max(1, ha // scale))
        a = np.asarray(ima.convert("L").resize(sa, LANCZOS), dtype=np.float32)
        b = np.asarray(imb.convert("L").resize(sa, LANCZOS), dtype=np.float32)
    h, w = a.shape

    # Pre-filter both tiles to suppress vignette/lighting and amplify
    # structural content (cells/rays). Phase correlation on the filtered
    # signal locks onto wood structure rather than the brightness gradient.
    a = _preprocess_for_alignment(a)
    b = _preprocess_for_alignment(b)

    # Phase correlation returns shift such that translating `b` by -shift
    # aligns it onto `a`. For h-pair where B sits at canvas (Tx, 0)
    # relative to A, shifting b by (0, -Tx) aligns it -> shift = (0, +Tx).
    # In skimage convention shift is (dy, dx).
    shift, error, _ = phase_cross_correlation(
        a, b, upsample_factor=10, normalization="phase"
    )
    dy_d, dx_d = float(shift[0]), float(shift[1])

    if axis == 0:
        # h-pair: positive Tx; out-of-band drift small
        if dx_d <= 0 or dx_d > w * 0.99:
            return None
        overlap_d = w - dx_d
        drift_d = dy_d
        if overlap_d < w * 0.005 or overlap_d > w * 0.65:
            return None
    else:
        if dy_d <= 0 or dy_d > h * 0.99:
            return None
        overlap_d = h - dy_d
        drift_d = dx_d
        if overlap_d < h * 0.005 or overlap_d > h * 0.65:
            return None

    quality = float(max(0.0, 1.0 - min(1.0, error)))
    return int(round(overlap_d * scale)), int(round(drift_d * scale)), quality


# ---------- seam-as-signal overlap optimisation -----------------------------

def _quick_stitch_pair(
    path_a: Path, path_b: Path, axis: int, overlap: int, downsample: int = 8,
    preprocess: bool = True,
) -> tuple[np.ndarray, int]:
    """Build a small grayscale canvas of two adjacent tiles at the given
    overlap, with B hard-pasted on top of A in the overlap zone. Returns
    (canvas, seam_position_in_canvas). The seam is the column (axis=0) or
    row (axis=1) where A's content stops being authoritative -- exactly
    where any stitch-discontinuity will manifest if the overlap is wrong.
    When `preprocess=True` (default), tiles are bandpass-filtered first
    so the seam-artifact metric measures structure-discontinuity rather
    than vignette-discontinuity (raw pixel values are dominated by the
    illumination gradient, which masks the true structural seam)."""
    with Image.open(path_a) as ima, Image.open(path_b) as imb:
        wa, ha = ima.size
        sa = (max(1, wa // downsample), max(1, ha // downsample))
        a = np.asarray(ima.convert("L").resize(sa, LANCZOS), dtype=np.float32)
        b = np.asarray(imb.convert("L").resize(sa, LANCZOS), dtype=np.float32)
    if preprocess:
        a = _preprocess_for_alignment(a)
        b = _preprocess_for_alignment(b)
    h, w = a.shape
    overlap_d = max(1, overlap // downsample)
    if axis == 0:
        step = max(1, w - overlap_d)
        canvas_w = step + w
        canvas = np.zeros((h, canvas_w), dtype=np.float32)
        canvas[:, :w] = a
        canvas[:, step : step + w] = b
        return canvas, step
    else:
        step = max(1, h - overlap_d)
        canvas_h = step + h
        canvas = np.zeros((canvas_h, w), dtype=np.float32)
        canvas[:h, :] = a
        canvas[step : step + h, :] = b
        return canvas, step


def _seam_artifact_score(
    canvas: np.ndarray, axis: int, seam_pos: int,
    baseline_half_window: int = 80,
) -> float:
    """Ratio of gradient AT the seam to median gradient nearby, excluding
    the seam itself. Correctly-stitched seam => ratio ≈ 1. Wrong stitch
    => discontinuity peak => ratio > 1. Doesn't penalise high *absolute*
    gradient (chalk lines and growth rings are SUPPOSED to be sharp);
    only the local excess above baseline matters."""
    if axis == 0:
        grad = np.abs(np.diff(canvas, axis=1))
        col_sum = grad.sum(axis=0)
        idx = min(seam_pos, len(col_sum) - 1)
    else:
        grad = np.abs(np.diff(canvas, axis=0))
        col_sum = grad.sum(axis=1)
        idx = min(seam_pos, len(col_sum) - 1)
    peak = float(col_sum[idx])
    s = max(0, idx - baseline_half_window)
    e = min(len(col_sum), idx + baseline_half_window)
    local = col_sum[s:e].copy()
    mask = np.ones(len(local), dtype=bool)
    si = idx - s
    guard = max(1, baseline_half_window // 8)
    mask[max(0, si - guard) : min(len(local), si + guard + 1)] = False
    if not mask.any():
        return 1.0
    baseline = float(np.median(local[mask]))
    return peak / max(baseline, 1.0)


def _chalk_continuity_score(
    canvas: np.ndarray, axis: int, seam_pos: int, half_window: int = 40,
) -> float:
    """Fraction of chalk-bearing rows (axis=0) or columns (axis=1) whose
    chalk fails to continue across the seam. Smaller is better; 0 means
    no chalk detected at all (returns neutral so the metric contributes
    nothing for non-chalk data)."""
    BRIGHT = 200.0
    h, w = canvas.shape
    if axis == 0:
        if seam_pos <= 1 or seam_pos >= w - 2: return 0.0
        left = canvas[:, max(0, seam_pos - half_window) : seam_pos]
        right = canvas[:, seam_pos : min(w, seam_pos + half_window)]
        l = (left > BRIGHT).any(axis=1); r = (right > BRIGHT).any(axis=1)
    else:
        if seam_pos <= 1 or seam_pos >= h - 2: return 0.0
        top = canvas[max(0, seam_pos - half_window) : seam_pos, :]
        bot = canvas[seam_pos : min(h, seam_pos + half_window), :]
        l = (top > BRIGHT).any(axis=0); r = (bot > BRIGHT).any(axis=0)
    either = l | r
    if either.sum() < 5:
        return 0.0
    broken = either & (~(l & r))
    return float(broken.sum()) / float(either.sum())


def _detect_overlap_via_seam_min(
    grid: dict, cols: list[int], rows: list[int],
    tile_w: int, tile_h: int, axis: int, log,
    initial_estimate: int | None = None,
) -> int | None:
    """Pick the overlap that minimises visible artefact on a representative
    middle-of-grid pair. If `initial_estimate` is given, search candidates
    around it (±20% relative); otherwise sweep 3%-45% of tile dim. The
    score combines local-gradient seam excess with chalk-line continuity
    breakage. Closed-loop optimisation: 'whatever produces the cleanest
    visual seam wins', regardless of how the candidates were generated."""
    # Pick a representative pair (middle of the grid)
    if axis == 0:
        if len(cols) < 2: return None
        ci = max(0, len(cols) // 2 - 1)
        c, c_next = cols[ci], cols[ci + 1]
        r = rows[len(rows) // 2]
        a = grid.get((c, r)); b = grid.get((c_next, r))
        dim = tile_w
    else:
        if len(rows) < 2: return None
        ri = max(0, len(rows) // 2 - 1)
        c = cols[len(cols) // 2]
        r, r_next = rows[ri], rows[ri + 1]
        a = grid.get((c, r)); b = grid.get((c, r_next))
        dim = tile_h
    if a is None or b is None:
        return None

    if initial_estimate is not None and 0 < initial_estimate < dim:
        # Narrow sweep around an existing estimate
        radius = max(40, int(0.10 * dim))
        candidates = list(range(
            max(4, initial_estimate - radius),
            min(dim - 1, initial_estimate + radius + 1),
            max(8, radius // 12),
        ))
    else:
        # Full sweep
        candidates = sorted(set(int(round(dim * pct)) for pct in
            (0.03, 0.05, 0.08, 0.12, 0.17, 0.22, 0.28, 0.35, 0.45)))
        candidates = [c for c in candidates if 4 <= c < dim]

    # Score = seam-artifact ratio on the bandpass-filtered canvas. The
    # filter suppresses vignette so the gradient peak at a wrong-overlap
    # seam stands out cleanly above the smooth-natural-content baseline.
    # Chalk-continuity bonus removed: in earlier tests it wasn't
    # discriminating (similar scores across right/wrong candidates) and
    # the filtered canvas no longer has raw bright pixels for it to use.
    scored: list[tuple[int, float]] = []
    for ov in candidates:
        canvas, seam = _quick_stitch_pair(a, b, axis, ov, preprocess=True)
        artifact = _seam_artifact_score(canvas, axis, seam)
        scored.append((ov, artifact))
    if not scored:
        return None
    scored.sort(key=lambda s: s[1])
    best_ov, best_score = scored[0]
    log(
        f"  seam-min ({['h','v'][axis]}-pair): best overlap={best_ov}px "
        f"(artifact={best_score:.2f}; {len(scored)} candidates)"
    )
    return best_ov


def _ncc_grid(
    a_gray: np.ndarray, b_gray: np.ndarray,
    expected_dx: int, expected_dy: int, search_radius: int,
) -> np.ndarray:
    """Compute the NCC value for every integer (dx, dy) in
    expected ± search_radius. Operates entirely on the inputs' pixel
    grid; caller is responsible for picking the appropriate scale."""
    h, w = a_gray.shape
    n = 2 * search_radius + 1
    grid = np.full((n, n), -np.inf, dtype=np.float32)
    for ddy in range(-search_radius, search_radius + 1):
        dy = expected_dy + ddy
        for ddx in range(-search_radius, search_radius + 1):
            dx = expected_dx + ddx
            x0a = max(0, dx); x1a = min(w, w + dx)
            y0a = max(0, dy); y1a = min(h, h + dy)
            if x1a - x0a < 8 or y1a - y0a < 8:
                continue
            sa = a_gray[y0a:y1a, x0a:x1a]
            sb = b_gray[y0a - dy : y1a - dy, x0a - dx : x1a - dx]
            if sa.shape != sb.shape or sa.size < 64:
                continue
            sxz = sa - sa.mean()
            syz = sb - sb.mean()
            denom = float(np.sqrt((sxz * sxz).sum() * (syz * syz).sum()))
            if denom < 1e-9: continue
            grid[ddy + search_radius, ddx + search_radius] = float((sxz * syz).sum() / denom)
    return grid


def _peak_with_subpixel(grid: np.ndarray, expected_dx: int, expected_dy: int, search_radius: int) -> tuple[float, float, float]:
    """Argmax of an NCC grid + parabolic sub-pixel refinement on the
    immediate neighbours of the integer peak."""
    if not np.isfinite(grid).any():
        return float(expected_dx), float(expected_dy), -1.0
    n = grid.shape[0]
    iy, ix = np.unravel_index(int(np.argmax(grid)), grid.shape)
    best_q = float(grid[iy, ix])
    best_dx = float(expected_dx + ix - search_radius)
    best_dy = float(expected_dy + iy - search_radius)

    def parabolic(y_m: float, y_0: float, y_p: float) -> float:
        denom = (y_m - 2.0 * y_0 + y_p)
        if denom == 0 or not np.isfinite(denom):
            return 0.0
        delta = 0.5 * (y_m - y_p) / denom
        if not np.isfinite(delta) or abs(delta) > 1.0:
            return 0.0
        return float(delta)

    if 0 < ix < n - 1 and np.isfinite(grid[iy, ix - 1]) and np.isfinite(grid[iy, ix + 1]):
        best_dx += parabolic(float(grid[iy, ix - 1]), best_q, float(grid[iy, ix + 1]))
    if 0 < iy < n - 1 and np.isfinite(grid[iy - 1, ix]) and np.isfinite(grid[iy + 1, ix]):
        best_dy += parabolic(float(grid[iy - 1, ix]), best_q, float(grid[iy + 1, ix]))
    return best_dx, best_dy, best_q


def _detect_blobs(strip: np.ndarray, max_count: int = 250) -> np.ndarray:
    """Detect dark-blob centres in a grayscale strip via DoG + local maxima.
    HIGH-PASS pre-filter (subtract strongly-blurred version) suppresses
    vignetting gradient -- otherwise the dark tile-edge band looks like a
    string of blobs along the boundary, all consistent across tiles, all
    voting for the same wrong-but-strong (a-b) peak in the constellation
    matcher."""
    if strip.size == 0 or strip.shape[0] < 8 or strip.shape[1] < 8:
        return np.empty((0, 2), dtype=np.float32)
    # High-pass: subtract a heavily-blurred version. sigma=30 px in the
    # downsampled strip = ~240 px in original = larger than any wood cell,
    # smaller than the vignette pattern → kills illumination gradient.
    hp = strip - gaussian_filter(strip, sigma=30.0)
    g_small = gaussian_filter(hp, sigma=1.5)
    g_large = gaussian_filter(hp, sigma=4.0)
    dog = g_large - g_small
    # Local maxima with min-spacing 5 px
    max_filt = maximum_filter(dog, size=5)
    is_peak = (dog == max_filt) & (dog > np.percentile(dog, 80))
    ys, xs = np.where(is_peak)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32)
    intensities = dog[ys, xs]
    order = np.argsort(intensities)[::-1][:max_count]
    return np.stack(
        [xs[order].astype(np.float32), ys[order].astype(np.float32)],
        axis=1,
    )


def _hough_translation(
    pts_a: np.ndarray, pts_b: np.ndarray,
    expected_dx: float, expected_dy: float,
    search_radius: float, bin_size: float = 1.0,
    prior_sigma: float = 0.0,
) -> tuple[float, float, int]:
    """Translation estimation by 2D histogram of all pairwise (b - a)
    differences -- generalised Hough transform for translation.

    Counter-intuitive insight: every pair (a_i, b_j) votes for the
    translation that maps a_i to b_j. The correct translation receives
    a vote from every TRUE inlier match; spurious pairs are scattered
    randomly across the histogram. The peak emerges at the true offset
    even with >50% outliers, no RANSAC iteration needed.

    Returns (dx, dy, vote_count). dx/dy are in the same units as the
    input points (sub-bin precision via Gaussian-smoothed argmax)."""
    if len(pts_a) < 3 or len(pts_b) < 3:
        return float(expected_dx), float(expected_dy), 0

    # Pairwise differences (a - b). Derivation: for matched feature pair
    # (a, b) representing same physical point, with B placed at canvas
    # offset (Tx, Ty) from A, we have a_local = b_local + (Tx, Ty), so
    # (a - b) = (Tx, Ty) -- the positive A->B offset we expect.
    dx_all = pts_a[:, 0:1] - pts_b[:, 0:1].T            # (N, M)
    dy_all = pts_a[:, 1:2] - pts_b[:, 1:2].T
    dx_flat = dx_all.ravel()
    dy_flat = dy_all.ravel()

    in_range = (
        (np.abs(dx_flat - expected_dx) < search_radius)
        & (np.abs(dy_flat - expected_dy) < search_radius)
    )
    dx_flat = dx_flat[in_range]
    dy_flat = dy_flat[in_range]
    if dx_flat.size == 0:
        return float(expected_dx), float(expected_dy), 0

    nbins = max(8, int(2 * search_radius / bin_size))
    hist, x_edges, y_edges = np.histogram2d(
        dx_flat, dy_flat,
        bins=nbins,
        range=[
            [expected_dx - search_radius, expected_dx + search_radius],
            [expected_dy - search_radius, expected_dy + search_radius],
        ],
    )
    # Smooth to give sub-bin peak resolution.
    smoothed = gaussian_filter(hist, sigma=1.0)
    if prior_sigma > 0.0:
        # Apply Gaussian prior centred on (expected_dx, expected_dy) so
        # spurious peaks far from the expected location get downweighted.
        # σ in *bin* units, not pixels.
        sigma_bins = prior_sigma / bin_size
        nx_p, ny_p = int(smoothed.shape[0]), int(smoothed.shape[1])
        bx, by = np.indices((nx_p, ny_p), dtype=np.float32)
        cx_bin = (nx_p - 1) / 2.0
        cy_bin = (ny_p - 1) / 2.0
        prior = np.exp(-(((bx - cx_bin) ** 2 + (by - cy_bin) ** 2) / (2.0 * sigma_bins ** 2)))
        smoothed = smoothed * prior
    if smoothed.max() <= 0:
        return float(expected_dx), float(expected_dy), 0
    ix, iy = np.unravel_index(int(np.argmax(smoothed)), smoothed.shape)
    # Parabolic sub-bin refinement on each axis (same idea as NCC parabolic fit)
    def parabolic(y_m: float, y_0: float, y_p: float) -> float:
        denom = y_m - 2.0 * y_0 + y_p
        if denom == 0 or not np.isfinite(denom):
            return 0.0
        delta = 0.5 * (y_m - y_p) / denom
        if abs(delta) > 1.0:
            return 0.0
        return float(delta)

    nx, ny = int(smoothed.shape[0]), int(smoothed.shape[1])
    cx = (x_edges[ix] + x_edges[ix + 1]) / 2
    cy = (y_edges[iy] + y_edges[iy + 1]) / 2
    if 0 < ix < nx - 1:
        cx += parabolic(float(smoothed[ix - 1, iy]), float(smoothed[ix, iy]), float(smoothed[ix + 1, iy])) * bin_size
    if 0 < iy < ny - 1:
        cy += parabolic(float(smoothed[ix, iy - 1]), float(smoothed[ix, iy]), float(smoothed[ix, iy + 1])) * bin_size
    return float(cx), float(cy), int(hist[ix, iy])


def _macro_bandpass(arr: np.ndarray, cell_period: float) -> np.ndarray:
    """Difference-of-Gaussians bandpass at the macro-feature scale.

    Keeps frequencies between σ_lo (kills cell-period signal) and σ_hi
    (kills slow illumination/vignette gradients). The output is what
    `_macro_seed_offset` correlates -- precompute it ONCE per tile in
    the caller and pass cropped overlap regions in, instead of running
    gaussian_filter per pair (which would recompute the same per-tile
    blur 4-8x for the typical 4-connected adjacency)."""
    sigma_lo = max(1.5, float(cell_period) * 0.6)
    sigma_hi = max(sigma_lo * 2.0, float(cell_period) * 4.0)
    arr_f = arr.astype(np.float32)
    return gaussian_filter(arr_f, sigma=sigma_lo) - gaussian_filter(arr_f, sigma=sigma_hi)


def _macro_seed_offset(
    a_band: np.ndarray, b_band: np.ndarray,
    expected_dx: float, expected_dy: float,
    search_radius: float,
) -> tuple[float, float, float] | None:
    """Coarse phase correlation on macro-bandpassed inputs to produce an
    UNAMBIGUOUS translation seed for the per-pair refinement.

    Why bandpass first: on periodic wood-cell texture the raw FFT cross-
    correlation surface has many near-equal peaks one cell-period apart
    (the off-by-one-cell failure mode). The DoG bandpass (computed by
    `_macro_bandpass`) attenuates both the cell-frequency band and the
    DC/illumination gradient, leaving only macro features (bark edge,
    heartwood/sapwood transition, disc outline). Those features are
    NON-PERIODIC, so the correlation surface has a single dominant peak
    regardless of how many cell rings span the overlap.

    The output replaces the nominal stage step as ORB's seed. ORB's
    histogram search can then be tightened to ±0.7 × cell_period
    around this seed; off-by-cell-period clusters lie outside that
    window and become unreachable.

    Inputs are pre-bandpassed full-tile arrays at thumbnail scale (use
    `_macro_bandpass`). Returns (seed_dx, seed_dy, confidence) in the
    same pixel units. Confidence is a peak-over-noise heuristic in
    [0, 1]; > 0.3 ≈ trustworthy macro lock. None when overlap is too
    small, std too low, or FFT fails."""
    h, w = a_band.shape
    dxi = int(round(expected_dx))
    dyi = int(round(expected_dy))
    ax0 = max(0, dxi); ax1 = min(w, w + dxi)
    ay0 = max(0, dyi); ay1 = min(h, h + dyi)
    if ax1 - ax0 < 32 or ay1 - ay0 < 32:
        return None
    a_ovl = a_band[ay0:ay1, ax0:ax1]
    b_ovl = b_band[ay0 - dyi:ay1 - dyi, ax0 - dxi:ax1 - dxi]
    if a_ovl.shape != b_ovl.shape:
        return None
    a_ovl = a_ovl - a_ovl.mean()
    b_ovl = b_ovl - b_ovl.mean()
    if a_ovl.std() < 0.1 or b_ovl.std() < 0.1:
        return None
    try:
        F1 = np.fft.rfft2(a_ovl)
        F2 = np.fft.rfft2(b_ovl)
        cc = np.fft.irfft2(F1 * F2.conj(), s=a_ovl.shape)
    except Exception:
        return None
    cc_shifted = np.fft.fftshift(cc)
    sh, sw = cc_shifted.shape
    cy, cx = sh // 2, sw // 2
    win = max(2, int(round(search_radius)))
    y0_w = max(0, cy - win); y1_w = min(sh, cy + win + 1)
    x0_w = max(0, cx - win); x1_w = min(sw, cx + win + 1)
    sub = cc_shifted[y0_w:y1_w, x0_w:x1_w]
    if sub.size == 0:
        return None
    idx = int(np.argmax(sub))
    sy, sx = idx // sub.shape[1], idx % sub.shape[1]
    sub_dy = float(sy - (cy - y0_w))
    sub_dx = float(sx - (cx - x0_w))
    peak = float(sub.max())
    # Peak-over-noise: how much does the peak exceed the surface std?
    # Real macro lock => peak >> std; random correlation => peak ≈ std.
    noise = float(sub.std()) + 1e-6
    confidence = float(min(1.0, max(0.0, (peak / noise - 3.0) / 7.0)))
    return expected_dx + sub_dx, expected_dy + sub_dy, confidence


def _orb_refine_pair_offset(
    a_full: np.ndarray, b_full: np.ndarray,
    expected_dx_full: float, expected_dy_full: float,
    search_radius_full: float,
    ecc_max_iter: int = 200,
    ecc_eps: float = 1e-6,
) -> tuple[float, float, float]:
    """Descriptor-based per-pair refinement: detect ORB keypoints in
    each tile, match by Hamming distance with cross-check, filter
    matches to those whose (pts_a - pts_b) translation lies within
    search_radius of the predicted (expected_dx, expected_dy), median
    of the inliers gives the refined offset. Returns (dx, dy, confidence)
    in the pixel space of the inputs. Callers scale up to full
    resolution.

    Why ORB beats my hand-rolled blob+Hough refinement on low-texture
    data: ORB descriptors are 256-bit binary signatures derived from
    intensity-comparison patterns around each keypoint, so matched
    points are CORRESPONDENCES (same physical feature), not just any
    nearby blob. The translation derived from N independent
    correspondences is the robust per-tile offset Fiji's stitcher
    computes."""
    try:
        import cv2  # type: ignore
    except ImportError:
        return float(expected_dx_full), float(expected_dy_full), 0.0
    if a_full.dtype != np.uint8:
        a_min = float(a_full.min()); a_rng = max(1.0, float(np.ptp(a_full)))
        b_min = float(b_full.min()); b_rng = max(1.0, float(np.ptp(b_full)))
        a_u8 = np.clip((a_full - a_min) / a_rng * 255, 0, 255).astype(np.uint8)
        b_u8 = np.clip((b_full - b_min) / b_rng * 255, 0, 255).astype(np.uint8)
    else:
        a_u8 = a_full; b_u8 = b_full

    # Chalk-only mask (no dark-pixel exclusion, no erosion buffer).
    feat_mask_a = (a_u8 < 200).astype(np.uint8) * 255
    feat_mask_b = (b_u8 < 200).astype(np.uint8) * 255

    orb = cv2.ORB_create(
        nfeatures=2000, scaleFactor=1.2, nlevels=6,
        edgeThreshold=8, fastThreshold=10,
    )
    kp_a, des_a = orb.detectAndCompute(a_u8, feat_mask_a)
    kp_b, des_b = orb.detectAndCompute(b_u8, feat_mask_b)
    if des_a is None or des_b is None or len(des_a) < 6 or len(des_b) < 6:
        return float(expected_dx_full), float(expected_dy_full), 0.0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des_a, des_b)
    if len(matches) < 6:
        return float(expected_dx_full), float(expected_dy_full), 0.0
    matches = sorted(matches, key=lambda m: m.distance)[:300]
    pts_a32 = np.array([kp_a[m.queryIdx].pt for m in matches], dtype=np.float32)
    pts_b32 = np.array([kp_b[m.trainIdx].pt for m in matches], dtype=np.float32)
    # Sub-pixel keypoint refinement.
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    try:
        cv2.cornerSubPix(a_u8, pts_a32, (5, 5), (-1, -1), criteria)
        cv2.cornerSubPix(b_u8, pts_b32, (5, 5), (-1, -1), criteria)
    except cv2.error:
        pass
    pts_a = pts_a32.astype(np.float64)
    pts_b = pts_b32.astype(np.float64)
    diffs = pts_a - pts_b

    err = np.sqrt(
        (diffs[:, 0] - expected_dx_full) ** 2
        + (diffs[:, 1] - expected_dy_full) ** 2
    )
    in_mask = err < search_radius_full
    if int(in_mask.sum()) < 4:
        return float(expected_dx_full), float(expected_dy_full), 0.0
    inliers = diffs[in_mask]
    orb_dx = float(np.median(inliers[:, 0]))
    orb_dy = float(np.median(inliers[:, 1]))
    confidence = min(1.0, len(inliers) / 20.0)

    # Single-scale ECC sub-pixel refinement on the overlap region.
    # ORB matches cells via descriptors; ECC iteratively MINIMISES
    # PIXEL-LEVEL INTENSITY MISMATCH for the last sub-pixel correction.
    # Strict trust (cc>=0.5, sanity ±10 px) -- this is the version that
    # the user confirmed gave best chalk-line alignment; multi-scale +
    # wider trust regressed.
    h, w = a_u8.shape
    dxi, dyi = int(round(orb_dx)), int(round(orb_dy))
    cx0, cx1 = max(0, dxi), min(w, dxi + w)
    cy0, cy1 = max(0, dyi), min(h, dyi + h)
    if cx1 - cx0 >= 32 and cy1 - cy0 >= 32:
        a_ovl = a_u8[cy0:cy1, cx0:cx1]
        b_ovl = b_u8[cy0 - dyi : cy1 - dyi, cx0 - dxi : cx1 - dxi]
        # ECC mask matches ORB's: chalk only.
        ecc_mask = (a_ovl < 200).astype(np.uint8) * 255
        if a_ovl.shape == b_ovl.shape:
            try:
                warp = np.eye(2, 3, dtype=np.float32)
                criteria = (
                    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT,
                    ecc_max_iter, ecc_eps,
                )
                cc, warp = cv2.findTransformECC(
                    a_ovl.astype(np.float32),
                    b_ovl.astype(np.float32),
                    warp,
                    cv2.MOTION_TRANSLATION,
                    criteria,
                    ecc_mask,
                )
                if cc > 0.5:
                    sub_dx = float(warp[0, 2])
                    sub_dy = float(warp[1, 2])
                    if abs(sub_dx) < 10 and abs(sub_dy) < 10:
                        return orb_dx + sub_dx, orb_dy + sub_dy, confidence
            except cv2.error:
                pass

    return orb_dx, orb_dy, confidence


def _refine_pair_offset(
    a_full: np.ndarray, b_full: np.ndarray,
    expected_dx_full: float, expected_dy_full: float,
    coarse_radius_full: int = 200,
) -> tuple[float, float, float]:
    """Refine (dx, dy) between two adjacent tile thumbnails. Tries
    feature-based ('star map of wood cells') alignment first; if too few
    features are found OR the constellation peak is weak, falls back to
    multi-scale NCC.

    a_full, b_full are downsampled-by-some-factor grayscale floats."""
    h, w = a_full.shape
    if h < 16 or w < 16:
        return float(expected_dx_full), float(expected_dy_full), 0.0

    # ----- feature-based primary path -----
    # Crop the EXPECTED OVERLAP REGIONS from each tile and run blob
    # detection on those strips only. Vastly fewer features = fewer
    # spurious matches in the histogram.
    ex_dx = int(round(expected_dx_full))
    ex_dy = int(round(expected_dy_full))
    # Overlap region in a's coords: x in [max(0, ex_dx), min(w, w+ex_dx)]
    ax0 = max(0, ex_dx); ax1 = min(w, w + ex_dx)
    ay0 = max(0, ex_dy); ay1 = min(h, h + ex_dy)
    bx0 = ax0 - ex_dx; bx1 = ax1 - ex_dx
    by0 = ay0 - ex_dy; by1 = ay1 - ex_dy
    pad = max(8, int(coarse_radius_full * 0.5))   # padding for the search range
    ax0_p = max(0, ax0 - pad); ax1_p = min(w, ax1 + pad)
    ay0_p = max(0, ay0 - pad); ay1_p = min(h, ay1 + pad)
    bx0_p = max(0, bx0 - pad); bx1_p = min(w, bx1 + pad)
    by0_p = max(0, by0 - pad); by1_p = min(h, by1 + pad)
    if ax1_p - ax0_p > 16 and ay1_p - ay0_p > 16 and bx1_p - bx0_p > 16 and by1_p - by0_p > 16:
        strip_a = a_full[ay0_p:ay1_p, ax0_p:ax1_p]
        strip_b = b_full[by0_p:by1_p, bx0_p:bx1_p]
        pts_a = _detect_blobs(strip_a, max_count=250)
        pts_b = _detect_blobs(strip_b, max_count=250)
        if len(pts_a) >= 4 and len(pts_b) >= 4:
            # Translate strip-local coords to tile-local coords (account
            # for crop origin).
            pts_a_tile = pts_a + np.array([ax0_p, ay0_p], dtype=np.float32)
            pts_b_tile = pts_b + np.array([bx0_p, by0_p], dtype=np.float32)
            dx_h, dy_h, votes = _hough_translation(
                pts_a_tile, pts_b_tile,
                expected_dx=ex_dx, expected_dy=ex_dy,
                search_radius=float(coarse_radius_full),
                bin_size=1.0,
            )
            # Vote count >= 8 means at least 8 cell pairs aligned to the
            # same translation -- a robust constellation match.
            if votes >= 8:
                # Confidence in [0, 1] approximated as inlier fraction
                # against the smaller point set.
                conf = min(1.0, votes / float(min(len(pts_a), len(pts_b))))
                return dx_h, dy_h, conf

    # ----- NCC fallback -----
    # Coarse stage at 8x further downsample, fine stage at 2x.
    a_c = a_full[::8, ::8]
    b_c = b_full[::8, ::8]
    ex_dx_c = int(round(expected_dx_full / 8))
    ex_dy_c = int(round(expected_dy_full / 8))
    coarse_radius = max(3, coarse_radius_full // 8)
    grid_c = _ncc_grid(a_c, b_c, ex_dx_c, ex_dy_c, coarse_radius)
    dx_c, dy_c, q_c = _peak_with_subpixel(grid_c, ex_dx_c, ex_dy_c, coarse_radius)
    if q_c <= 0:
        return float(expected_dx_full), float(expected_dy_full), q_c
    a_f = a_full[::2, ::2]
    b_f = b_full[::2, ::2]
    ex_dx_f = int(round(dx_c * 4))
    ex_dy_f = int(round(dy_c * 4))
    fine_radius = 3
    grid_f = _ncc_grid(a_f, b_f, ex_dx_f, ex_dy_f, fine_radius)
    dx_f, dy_f, q_f = _peak_with_subpixel(grid_f, ex_dx_f, ex_dy_f, fine_radius)
    return dx_f * 2.0, dy_f * 2.0, max(q_c, q_f)


def _edge_phase_corr_correction(
    a: np.ndarray, b: np.ndarray,
    dx_seed: float, dy_seed: float,
    downsample: int = 2,
) -> tuple[float, float] | None:
    """Phase correlation on Canny edge maps of the overlap region.

    Why edges: Canny detects edges where the GRADIENT exceeds a
    threshold. A sharp wood-cell edge in A and a slightly-blurry
    counterpart in B both produce a thin edge segment at the same
    location (within ±1-2 px). The edge map's FFT energy is dominated
    by the spatial *positions* of edges, not their fine-grained
    texture, so the correlation peak is sharper and less polluted by
    cell-row periodicity.

    Used as an INDEPENDENT third vote alongside ORB and standard
    phase correlation (which votes on raw intensity FFT). When all
    three agree, confidence is high; disagreement signals an
    ambiguous pair.
    """
    try:
        import cv2  # type: ignore
    except ImportError:
        return None
    h, w = a.shape
    dxi = int(round(dx_seed))
    dyi = int(round(dy_seed))
    ax0 = max(0, dxi); ax1 = min(w, w + dxi)
    ay0 = max(0, dyi); ay1 = min(h, h + dyi)
    if ax1 - ax0 < 64 or ay1 - ay0 < 64:
        return None
    a_ovl = a[ay0:ay1, ax0:ax1]
    b_ovl = b[ay0 - dyi: ay1 - dyi, ax0 - dxi: ax1 - dxi]
    if a_ovl.shape != b_ovl.shape:
        return None
    if downsample > 1:
        a_ovl = a_ovl[::downsample, ::downsample]
        b_ovl = b_ovl[::downsample, ::downsample]
    # Cache may pass uint8 to save RAM; clip-and-cast to uint8 either way
    # for cv2.Canny which requires CV_8U.
    a_u8 = np.clip(a_ovl, 0, 255).astype(np.uint8) if a_ovl.dtype != np.uint8 else a_ovl
    b_u8 = np.clip(b_ovl, 0, 255).astype(np.uint8) if b_ovl.dtype != np.uint8 else b_ovl
    try:
        a_edges = cv2.Canny(a_u8, 50, 150)
        b_edges = cv2.Canny(b_u8, 50, 150)
    except cv2.error:
        return None
    # Need enough edge pixels in both for FFT correlation to be meaningful.
    if int(a_edges.sum()) < 1000 or int(b_edges.sum()) < 1000:
        return None
    a_f = a_edges.astype(np.float32)
    b_f = b_edges.astype(np.float32)
    try:
        F1 = np.fft.rfft2(a_f)
        F2 = np.fft.rfft2(b_f)
        cc = np.fft.irfft2(F1 * F2.conj(), s=a_f.shape)
    except Exception:
        return None
    cc_shifted = np.fft.fftshift(cc)
    sh, sw = cc_shifted.shape
    idx_flat = int(np.argmax(cc_shifted))
    ry, rx = int(idx_flat // sw), int(idx_flat % sw)
    cy, cx = sh // 2, sw // 2
    sub_y = float(ry - cy)
    sub_x = float(rx - cx)
    if 0 < ry < sh - 1:
        ym, y0, yp = float(cc_shifted[ry-1, rx]), float(cc_shifted[ry, rx]), float(cc_shifted[ry+1, rx])
        denom = ym - 2*y0 + yp
        if denom != 0:
            d = 0.5*(ym - yp) / denom
            if abs(d) < 1.0:
                sub_y += d
    if 0 < rx < sw - 1:
        xm, x0, xp = float(cc_shifted[ry, rx-1]), float(cc_shifted[ry, rx]), float(cc_shifted[ry, rx+1])
        denom = xm - 2*x0 + xp
        if denom != 0:
            d = 0.5*(xm - xp) / denom
            if abs(d) < 1.0:
                sub_x += d
    sub_dx = sub_x * downsample
    sub_dy = sub_y * downsample
    bound = 0.05 * min(h, w)
    if abs(sub_dx) > bound or abs(sub_dy) > bound:
        return None
    return sub_dx, sub_dy


def _seam_qa_overlap_shift(
    a: np.ndarray, b: np.ndarray,
    dx_seed: float, dy_seed: float,
    max_residual_full: float = 30.0,
) -> tuple[float, float, float] | None:
    """Mirror of seam_qa.py's `_measure_pair_misalignment` for use as a
    final per-pair refinement on the lstsq-solved canvas.
    Same FFT cross-correlation, adaptive downsample, simple argmax in a
    window of ±max_residual_full -- no multi-peak scoring, no blur
    matching. Operates on pre-loaded grayscale arrays seeded at
    (dx_seed, dy_seed) where dx_seed = pos_b.x - pos_a.x. Returns the
    additional shift to apply to bring B into peak agreement with A,
    plus a peak/noise confidence in [0, 1] (clipped at 1.0). None when
    the overlap is too small or has insufficient std.
    Use this for final-refine: by definition it finds the same peak
    seam_qa reports, so applying its correction zeroes seam_qa's metric
    on that pair (modulo cell-period-quantised drift in subsequent pairs)."""
    h, w = a.shape
    dxi = int(round(dx_seed))
    dyi = int(round(dy_seed))
    ax0 = max(0, dxi); ax1 = min(w, w + dxi)
    ay0 = max(0, dyi); ay1 = min(h, h + dyi)
    if ax1 - ax0 < 32 or ay1 - ay0 < 32:
        return None
    a_ovl = a[ay0:ay1, ax0:ax1]
    b_ovl = b[ay0 - dyi: ay1 - dyi, ax0 - dxi: ax1 - dxi]
    if a_ovl.shape != b_ovl.shape:
        return None
    a_n = a_ovl.astype(np.float32) - a_ovl.astype(np.float32).mean()
    b_n = b_ovl.astype(np.float32) - b_ovl.astype(np.float32).mean()
    if a_n.std() < 1.0 or b_n.std() < 1.0:
        return None
    h_o, w_o = a_n.shape
    DS = 4 if max(h_o, w_o) > 1024 else 1
    if DS > 1:
        a_n = a_n[::DS, ::DS]
        b_n = b_n[::DS, ::DS]
    try:
        F1 = np.fft.rfft2(a_n)
        F2 = np.fft.rfft2(b_n)
        cc = np.fft.irfft2(F1 * F2.conj(), s=a_n.shape)
    except Exception:
        return None
    cc_shifted = np.fft.fftshift(cc)
    sh, sw = cc_shifted.shape
    bound_full = max(20, int(max_residual_full))
    b_ds = max(1, bound_full // DS)
    cy, cx = sh // 2, sw // 2
    win = cc_shifted[max(0, cy - b_ds): cy + b_ds + 1,
                      max(0, cx - b_ds): cx + b_ds + 1]
    if win.size == 0:
        return None
    idx = int(np.argmax(win))
    wy, wx = idx // win.shape[1], idx % win.shape[1]
    sub_y = float(wy - b_ds) * DS
    sub_x = float(wx - b_ds) * DS
    peak = float(win.max())
    noise = float(win.std()) + 1e-6
    confidence = float(min(1.0, max(0.0, (peak / noise - 3.0) / 7.0)))
    return sub_x, sub_y, confidence


def _phase_corr_correction(
    a: np.ndarray, b: np.ndarray,
    dx_seed: float, dy_seed: float,
    downsample: int = 2,
    score_threshold: float = 0.95,
    max_residual_full: float = 100.0,
    blur_match: bool = True,
    cell_period_hint: float | None = None,
) -> tuple[float, float, float] | None:
    """Multi-peak FFT phase correlation with optional blur-matching.

    Why multi-peak, not just argmax: on uniform wood-texture overlaps
    the cross-correlation surface has many near-equal peaks (verified on
    CMN c1r1→c1r2: top 10 peaks all within 4% of the global max,
    spaced by the cell-ring period). The global max is *not*
    unambiguously the correct alignment. ORB (entering as the seed)
    matches descriptor keypoints — physical correspondences, not FFT
    energy — and is more robust to the periodicity. Picking the
    phase-corr peak closest to ORB combines ORB's robustness with
    phase-corr's sub-pixel precision.

    Why blur-match: when one tile is sharp (high lap-var) and the other
    is z-stack-blurry, phase correlation locks onto the fine-grained
    cell texture only present in the sharp tile, finding alignments
    that don't correspond to physical features in the blurry tile.
    Blurring the sharper overlap to roughly match the blurrier one's
    spectrum forces phase correlation onto the broader features (cell
    GROUPS, growth rings, chalk lines) that survive in both. Targeted
    at the CMN-style sharp/blurry row seams the user flagged.

    ``max_residual_full`` (in full-res px) bounds how far a candidate
    peak can be from the seed. If ``cell_period_hint`` is supplied, the
    bound tightens to ``min(max_residual_full, 0.6 * cell_period)`` so
    the picker cannot select a peak one wood-cell period away from the
    seed -- the classic off-by-one-cell failure mode on periodic data.

    Returned: (sub_dx, sub_dy, peak_ratio) where peak_ratio = top1 / top2
    of all candidate peaks (capped at 10.0). Ratio close to 1.0 = the CC
    surface had multiple equally-strong peaks (= ambiguous, off-by-cell
    risk); ratio above ~2 = the chosen peak dominates and is reliable.
    None on too-small overlap, low std, or out-of-bound chosen offset.
    """
    h, w = a.shape
    dxi = int(round(dx_seed))
    dyi = int(round(dy_seed))
    ax0 = max(0, dxi); ax1 = min(w, w + dxi)
    ay0 = max(0, dyi); ay1 = min(h, h + dyi)
    if ax1 - ax0 < 64 or ay1 - ay0 < 64:
        return None
    a_ovl = a[ay0:ay1, ax0:ax1]
    b_ovl = b[ay0 - dyi: ay1 - dyi, ax0 - dxi: ax1 - dxi]
    if a_ovl.shape != b_ovl.shape:
        return None
    if downsample > 1:
        a_ovl = a_ovl[::downsample, ::downsample]
        b_ovl = b_ovl[::downsample, ::downsample]
    # Cache stores uint8 to save RAM; cast the overlap slice (5x smaller
    # than the full tile) to float32 here so the FFT path stays in
    # single-precision and gaussian_filter doesn't truncate to uint8.
    if a_ovl.dtype != np.float32:
        a_ovl = a_ovl.astype(np.float32)
        b_ovl = b_ovl.astype(np.float32)
    if a_ovl.std() < 5.0 or b_ovl.std() < 5.0:
        return None
    if blur_match:
        # Per-overlap sharpness via Laplacian variance. If the ratio is
        # > 2x, blur the sharper one toward the blurrier. Sigma chosen
        # by the rough scaling lap_var ∝ σ⁻⁴ for natural images:
        # σ ≈ ratio^(1/4). Cap at σ=2 px (avoid over-blurring on
        # pathological cases).
        try:
            import cv2  # type: ignore
            la = float(cv2.Laplacian(a_ovl, cv2.CV_32F).var())
            lb = float(cv2.Laplacian(b_ovl, cv2.CV_32F).var())
        except Exception:
            la = lb = 0.0
        if la > 0 and lb > 0:
            ratio = max(la, lb) / min(la, lb)
            if ratio > 2.0:
                sigma = min(2.0, ratio ** 0.25 - 1.0)
                if sigma > 0.3:
                    if la > lb:
                        a_ovl = gaussian_filter(a_ovl, sigma=sigma)
                    else:
                        b_ovl = gaussian_filter(b_ovl, sigma=sigma)

    sh, sw = a_ovl.shape
    try:
        F1 = np.fft.rfft2(a_ovl)
        F2 = np.fft.rfft2(b_ovl)
        cc = np.fft.irfft2(F1 * F2.conj(), s=a_ovl.shape)
    except Exception:
        return None
    cc_shifted = np.fft.fftshift(cc)

    # Peak detection: a pixel is a local maximum if it equals the max in
    # its 11×11 neighbourhood. Window size is generous enough that two
    # peaks one cell-ring apart count as separate maxima.
    local_max_mask = cc_shifted == maximum_filter(cc_shifted, size=11)
    if not local_max_mask.any():
        return None
    coords = np.argwhere(local_max_mask)
    values = cc_shifted[local_max_mask]
    order = np.argsort(-values)
    top_score = float(values[order[0]])
    if top_score <= 0:
        return None

    # Top1 / top2 ratio across ALL detected local maxima -- diagnostic of
    # CC-surface ambiguity. Cap at 10.0 so unique-peak surfaces don't
    # dominate downstream weighting; clip floor at 1.0 by definition.
    if len(order) >= 2:
        top2_score = float(values[order[1]])
        peak_ratio = min(10.0, top_score / max(top2_score, 1e-9))
    else:
        peak_ratio = 10.0

    # Candidate peaks: within score_threshold × top, AND within
    # max_residual_full of (0, 0) shift. Tighten bound when we know the
    # cell period -- 0.6 × period puts the boundary inside one period so
    # a peak at the next period over can never win.
    max_res_full = max_residual_full
    if cell_period_hint is not None and cell_period_hint > 0:
        max_res_full = min(max_res_full, 0.6 * cell_period_hint)
    max_res_ds = max_res_full / downsample
    cy, cx = sh // 2, sw // 2
    best_dist = None
    best_idx = None
    for k in order[:20]:  # K = 20 is plenty for our typical CC surfaces
        v = float(values[k])
        if v < score_threshold * top_score:
            break
        ry, rx = coords[k]
        sy_ds = ry - cy
        sx_ds = rx - cx
        dist_ds = float(np.hypot(sx_ds, sy_ds))
        if dist_ds > max_res_ds:
            continue
        if best_dist is None or dist_ds < best_dist:
            best_dist = dist_ds
            best_idx = (int(ry), int(rx))
    if best_idx is None:
        # Fallback: no peak within the residual bound. Use the global
        # max (preserves prior behaviour for clean pairs).
        ry, rx = coords[order[0]]
        best_idx = (int(ry), int(rx))

    ry, rx = best_idx
    # Parabolic sub-pixel refinement around (ry, rx).
    sub_y = float(ry - cy)
    sub_x = float(rx - cx)
    if 0 < ry < sh - 1:
        ym, y0, yp = float(cc_shifted[ry - 1, rx]), float(cc_shifted[ry, rx]), float(cc_shifted[ry + 1, rx])
        denom = ym - 2 * y0 + yp
        if denom != 0:
            d = 0.5 * (ym - yp) / denom
            if abs(d) < 1.0:
                sub_y += d
    if 0 < rx < sw - 1:
        xm, x0, xp = float(cc_shifted[ry, rx - 1]), float(cc_shifted[ry, rx]), float(cc_shifted[ry, rx + 1])
        denom = xm - 2 * x0 + xp
        if denom != 0:
            d = 0.5 * (xm - xp) / denom
            if abs(d) < 1.0:
                sub_x += d

    sub_dy = sub_y * downsample
    sub_dx = sub_x * downsample
    bound = 0.05 * min(h, w)
    if abs(sub_dx) > bound or abs(sub_dy) > bound:
        return None
    return sub_dx, sub_dy, peak_ratio


# Backwards-compatible alias for callers that still expect the ECC name.
_ecc_inline = _phase_corr_correction


def _measure_pair_patches(
    a: np.ndarray, b: np.ndarray,
    dx: float, dy: float,
    n_patches_along: int = 4,
    ncc_min: float = 0.55,
    search: int = 32,
) -> list[tuple[float, float, float, float, float]]:
    """Subdivide the overlap rectangle along its long axis into N patches and
    NCC-refine each. Returns list of (xa, ya, xb, yb, ncc) tuples in
    tile-local coords -- the same physical point appears at (xa, ya) in
    tile A and (xb, yb) in tile B. The spatial pattern of (xa - xb, ya - yb)
    over the overlap reveals scale drift between tiles.

    The ``search`` window is wide (±32 px in thumbnail-space, ~160 px at
    full-res with the 5x downsample) because the per-pair (dx, dy) is the
    *median* offset across the whole overlap; patches near the edges have
    locally-different displacements when there's any scale mismatch
    between the two tiles, plus any blurry-tile sub-pixel noise.
    """
    import cv2  # type: ignore
    h, w = a.shape
    ex_dx = int(round(dx))
    ex_dy = int(round(dy))
    ax0 = max(0, ex_dx); ax1 = min(w, w + ex_dx)
    ay0 = max(0, ex_dy); ay1 = min(h, h + ex_dy)
    ovl_w = ax1 - ax0
    ovl_h = ay1 - ay0
    if ovl_w < 64 or ovl_h < 64:
        return []
    if ovl_w > ovl_h:
        n_along = n_patches_along; n_cross = max(1, n_patches_along // 4)
    else:
        n_along = max(1, n_patches_along // 4); n_cross = n_patches_along
    patch_w = ovl_w // n_along
    patch_h = ovl_h // n_cross
    patch_size = min(patch_w, patch_h, 192)
    if patch_size < 48:
        return []
    out: list[tuple[float, float, float, float, float]] = []
    for j in range(n_cross):
        for i in range(n_along):
            cx_a = ax0 + (i + 0.5) * patch_w
            cy_a = ay0 + (j + 0.5) * patch_h
            x0a = int(cx_a - patch_size / 2); x1a = x0a + patch_size
            y0a = int(cy_a - patch_size / 2); y1a = y0a + patch_size
            x0b = x0a - ex_dx - search; x1b = x1a - ex_dx + search
            y0b = y0a - ex_dy - search; y1b = y1a - ex_dy + search
            if x0a < 0 or y0a < 0 or x1a > w or y1a > h:
                continue
            if x0b < 0 or y0b < 0 or x1b > w or y1b > h:
                continue
            patch_a = a[y0a:y1a, x0a:x1a].astype(np.float32)
            search_b = b[y0b:y1b, x0b:x1b].astype(np.float32)
            if patch_a.std() < 5.0 or search_b.std() < 5.0:
                continue
            res = cv2.matchTemplate(search_b, patch_a, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val < ncc_min:
                continue
            cx_b = x0b + max_loc[0] + patch_size / 2.0
            cy_b = y0b + max_loc[1] + patch_size / 2.0
            out.append((float(cx_a), float(cy_a), float(cx_b), float(cy_b), float(max_val)))
    return out
