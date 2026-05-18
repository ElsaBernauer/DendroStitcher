"""balance.py — illumination/colour balancing for the stitcher.

Two independent corrections, each opt-in via stitch.py CLI:

- ``estimate_flat_field`` (--flat-field): radial polynomial fit to the
  median-across-tiles luminance. Produces a per-pixel multiplicative
  correction that brightens vignette darkening without leaking
  specimen structure (the pure-radial fit can't pick up tile-aligned
  content variation).

- ``estimate_tile_gains`` (default ON): per-tile RGB affine in
  mean-preserving form (corrected = mu + (raw - mu) * gain). Solved by
  least-squares over every overlapping pair such that means agree in
  the overlap. Removes per-tile auto-exposure / white-balance drift
  without darkening saturated content (chalk lines).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from PIL.Image import Resampling
from scipy.ndimage import zoom

LANCZOS = Resampling.LANCZOS


def estimate_flat_field(folder: Path, coords: dict, downsample: int, log) -> np.ndarray | None:
    """Estimate the lens vignette by fitting a smooth radial polynomial to
    the median-across-tiles luminance. A pure radial fit cannot pick up any
    tile-aligned content variation, so this is robust against the median
    leaking specimen structure into the correction (which an unsmoothed
    median does, producing visible vertical/horizontal bands)."""
    THUMB = 128
    paths = [folder / f for f in coords if (folder / f).exists()]
    if len(paths) < 4:
        log("  flat-field: <4 tiles, skipping correction")
        return None

    with Image.open(paths[0]) as _probe:
        full_w, full_h = _probe.size
        scale = THUMB / min(_probe.size)
        sz = (max(1, int(_probe.size[0] * scale)), max(1, int(_probe.size[1] * scale)))

    def _load_thumb(path):
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB").resize(sz, LANCZOS), dtype=np.float32)

    with ThreadPoolExecutor(max_workers=min(8, len(paths))) as _ex:
        thumbs = list(_ex.map(_load_thumb, paths))
    stack = np.stack(thumbs, axis=0)
    illum = np.median(stack, axis=0)
    sh, sw = illum.shape[:2]
    # Fit a radial polynomial in luminance: I(r) = a + b r^2 + c r^4
    lum = illum.mean(axis=2)
    cy, cx = sh / 2.0, sw / 2.0
    yy, xx = np.indices((sh, sw), dtype=np.float32)
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    A = np.stack([np.ones_like(r.ravel()), r.ravel() ** 2, r.ravel() ** 4], axis=1)
    coeffs, *_ = np.linalg.lstsq(A, lum.ravel(), rcond=None)
    illum_radial = (
        coeffs[0] + coeffs[1] * r ** 2 + coeffs[2] * r ** 4
    ).astype(np.float32)
    # Correction normalised so peak = 1.0 (only ever brightens, never darkens)
    target = float(illum_radial.max())
    correction_small = (target / np.clip(illum_radial, 0.3 * target, None)).astype(np.float32)
    correction_small = np.repeat(correction_small[..., None], 3, axis=2)

    out_w = full_w // downsample
    out_h = full_h // downsample
    correction = np.asarray(
        zoom(correction_small, (out_h / sh, out_w / sw, 1), order=3),
        dtype=np.float32,
    )
    np.clip(correction, 1.0, 4.0, out=correction)
    getattr(log, "debug", log)(
        f"  flat-field (radial fit, coeffs={coeffs.round(4).tolist()}): "
        f"correction range [{correction.min():.2f}, {correction.max():.2f}]"
    )
    return correction


def estimate_tile_gains(
    folder: Path, coords: dict, log,
    gain_clamp: tuple[float, float] = (0.85, 1.18),
) -> dict[str, np.ndarray] | None:
    """Per-tile RGB gain solved from the constraint that each pair of
    overlapping tiles must agree on colour in their overlap region (same
    physical content captured by two tiles). Builds one linear constraint
    per overlapping pair: log(g_i) - log(g_j) = log(mean_j) - log(mean_i).
    Solves least-squares with a sum-to-zero pin. Robust regardless of
    whether tiles contain specimen or background -- only relative agreement
    in overlaps matters.

    ``gain_clamp`` bounds the per-channel gain post-solve. Default
    (0.85, 1.18) was tuned empirically: every specimen's solver hits
    both bounds, but widening (e.g. (0.70, 1.40)) regresses the
    tile-interior hue metric -- the LSQ pin on tile 0 (gain=1.0)
    creates a systemic gain disparity that grows with the clamp width
    and shows up as bigger interior-colour jumps at seams. Override
    via --gain-clamp when experimenting."""
    THUMB_LONG = 512
    name_path = [(f, folder / f) for f in coords if (folder / f).exists()]
    if len(name_path) < 2:
        return None
    with Image.open(name_path[0][1]) as im:
        full_w, full_h = im.size
    scale = min(THUMB_LONG / full_w, THUMB_LONG / full_h)
    tw_t = max(1, int(full_w * scale))
    th_t = max(1, int(full_h * scale))

    def _load_rgb_thumb(path):
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB").resize((tw_t, th_t), LANCZOS), dtype=np.float32)

    # Parallel JPEG decode (libjpeg-turbo releases GIL).
    name_to_idx: dict[str, int] = {fname: i for i, (fname, _) in enumerate(name_path)}
    with ThreadPoolExecutor(max_workers=min(8, len(name_path))) as _ex:
        arrs: list[np.ndarray] = list(_ex.map(_load_rgb_thumb, [p for _, p in name_path]))

    rows: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    seen_pairs: set[tuple[int, int]] = set()
    items = list(coords.items())
    for fa, (xa, ya) in items:
        if fa not in name_to_idx:
            continue
        ia = name_to_idx[fa]
        for fb, (xb, yb) in items:
            if fb == fa or fb not in name_to_idx:
                continue
            ib = name_to_idx[fb]
            key = (min(ia, ib), max(ia, ib))
            if key in seen_pairs:
                continue
            x0, y0 = max(xa, xb), max(ya, yb)
            x1, y1 = min(xa + full_w, xb + full_w), min(ya + full_h, yb + full_h)
            if x1 - x0 < full_w * 0.05 or y1 - y0 < full_h * 0.05:
                continue
            ax0 = int(round((x0 - xa) * scale)); ax1 = int(round((x1 - xa) * scale))
            ay0 = int(round((y0 - ya) * scale)); ay1 = int(round((y1 - ya) * scale))
            bx0 = int(round((x0 - xb) * scale)); bx1 = int(round((x1 - xb) * scale))
            by0 = int(round((y0 - yb) * scale)); by1 = int(round((y1 - yb) * scale))
            h_min = max(0, min(ay1 - ay0, by1 - by0))
            w_min = max(0, min(ax1 - ax0, bx1 - bx0))
            if h_min < 4 or w_min < 4:
                continue
            patch_a = arrs[ia][ay0:ay0 + h_min, ax0:ax0 + w_min]
            patch_b = arrs[ib][by0:by0 + h_min, bx0:bx0 + w_min]
            rows.append((ia, ib, patch_a.mean(axis=(0, 1)), patch_b.mean(axis=(0, 1))))
            seen_pairs.add(key)

    if not rows:
        log("  tile-gain: no overlapping pairs found, skipping")
        return None

    # Mean-preserving correction: corrected = mu + (raw - mu) * gain, stored as
    # (a, b) so the renderer applies arr*a + b uniformly with b = (1-a)*mu.
    # White-saturated content (chalk lines, reflections) maps consistently
    # across tiles, eliminating the per-tile colour casts the pure-multiplica-
    # tive solver produced at high-contrast features. mu = per-channel median
    # of per-tile representative colours (median is robust to background-only
    # tiles).
    n = len(name_path)
    tile_means = np.stack(
        [np.median(arrs[i].reshape(-1, 3), axis=0) for i in range(n)], axis=0
    )
    global_mean = np.median(tile_means, axis=0)
    affine = np.tile(np.array([1, 1, 1, 0, 0, 0], dtype=np.float32), (n, 1))
    PIN_W = 100.0
    for ch in range(3):
        A = np.zeros((len(rows) + 1, n), dtype=np.float64)
        rhs = np.zeros(len(rows) + 1, dtype=np.float64)
        mu = float(global_mean[ch])
        for k, (ia, ib, ma, mb) in enumerate(rows):
            A[k, ia] = ma[ch] - mu
            A[k, ib] = -(mb[ch] - mu)
        A[len(rows), 0] = PIN_W
        rhs[len(rows)] = PIN_W * 1.0
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        affine[:, ch] = sol
        affine[:, ch + 3] = (1.0 - sol) * mu
    np.clip(affine[:, :3], float(gain_clamp[0]), float(gain_clamp[1]), out=affine[:, :3])
    affine[:, 3] = (1.0 - affine[:, 0]) * global_mean[0]
    affine[:, 4] = (1.0 - affine[:, 1]) * global_mean[1]
    affine[:, 5] = (1.0 - affine[:, 2]) * global_mean[2]
    log(f"      tile gains: range {affine[:, :3].min():.2f}-{affine[:, :3].max():.2f} ({len(rows)} pairs)")
    getattr(log, "debug", log)(
        f"  tile-gain detail: mean-preserving, mu={global_mean.round(1).tolist()}"
    )
    return {name_path[i][0]: affine[i] for i in range(n)}
