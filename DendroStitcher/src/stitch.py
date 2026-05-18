#!/usr/bin/env python3
"""
stitch.py — stitch grids of overlapping JPEG tiles into one panorama.

Tiles are named ``col_XXXX_row_XXXX*.jpg``. Coordinates come from, in
priority order:
  1. ``TileConfiguration.registered.txt`` (Fiji per-tile refined positions)
  2. ``TileConfiguration.txt``            (Fiji nominal uniform grid)
  3. Filename + NCC overlap detection     (auto-grid fallback / --auto-grid)

Per folder, two outputs land in --out:
  <folder>_full.tif      lossless full-resolution stitch (BigTIFF + deflate)
  <folder>_preview.jpg   JPEG <= 8 MB for visual verification

Pipeline (each step independent / opt-out-able):
  1. Resolve coords (Fiji file or auto-grid). --auto-grid forces #3.
  2. Per-pair NCC refinement of the initial coords (--no-refine to skip).
     Recovers GigaMacro stage drift the uniform/nominal grid cannot model.
     Equivalent to what Fiji produces in TileConfiguration.registered.txt;
     a near-no-op when applied on top of an already-registered file, a
     significant improvement when applied on top of a uniform/auto grid.
  3. Optional radial-fit vignette correction (--flat-field).
  4. Per-tile mean-preserving RGB gain (corrected = mu + (raw-mu)*gain),
     solved from overlap-region constraints. White-saturated content
     (chalk lines) stays uniform across tiles. --no-tile-match to skip.
  5. Compositor: feather (default), winner-take-all, or hard.

--test downsamples tiles 4x IN MEMORY before stitching for fast iteration.
Originals are read-only; outputs go to --out (default ./_stitched).
"""
from __future__ import annotations

# Silence libva's GPU-probing chatter on systems with NVIDIA cards. Without
# this, cv2 import triggers libva to enumerate hardware video accelerators
# and prints "pci id for fd N: 10de:XXXX, driver (null)" to stderr -- harmless
# but noisy. Must be set before cv2 is loaded anywhere in the process.
import os as _os
_os.environ.setdefault("LIBVA_MESSAGING_LEVEL", "0")

import argparse
import re
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image
from PIL.Image import Resampling
from balance import estimate_flat_field, estimate_tile_gains
from canvas import (
    ProgressBar,
    _build_canvas_winner,
    build_canvas,
    save_full,
    save_preview,
    verify,
)
from match import (
    _orb_pair_offset, _phase_corr_pair,
    _detect_pair_overlap, _detect_overlap_via_seam_min,
    _macro_bandpass, _macro_seed_offset,
    _orb_refine_pair_offset, _refine_pair_offset,
    _phase_corr_correction, _edge_phase_corr_correction,
    _measure_pair_patches, _seam_qa_overlap_shift,
)

Image.MAX_IMAGE_PIXELS = None  # we know what we're doing; disable decompression-bomb guard
LANCZOS = Resampling.LANCZOS

TILE_RE = re.compile(r"col_(\d+)_row_(\d+)_zstacked\.jpg$", re.IGNORECASE)
COORD_RE = re.compile(r"^(.+?);\s*[^;]*;\s*\(([-\d.eE+]+),\s*([-\d.eE+]+)\)\s*$")
PREVIEW_TARGET_BYTES = 8 * 1024 * 1024
TEST_DOWNSAMPLE = 4


def parse_tile_config(path: Path) -> dict[str, tuple[float, float]]:
    coords: dict[str, tuple[float, float]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("dim"):
            continue
        m = COORD_RE.match(line)
        if m:
            coords[m.group(1).strip()] = (float(m.group(2)), float(m.group(3)))
    return coords


def load_coords(folder: Path, prefer_nominal: bool):
    nominal = folder / "TileConfiguration.txt"
    registered = folder / "TileConfiguration.registered.txt"
    order = [nominal, registered] if prefer_nominal else [registered, nominal]
    for c in order:
        if c.exists():
            return parse_tile_config(c), c.name
    return None, None


# ---------- JPG-only fallback (no Fiji metadata) -----------------------------

NCC_MIN = 0.5
DEFAULT_OVERLAP_PCT = 0.20


def auto_grid_coords(
    folder: Path, log,
    manual_overlap_x: int | None = None,
    manual_overlap_y: int | None = None,
) -> tuple[dict, str] | tuple[None, None]:
    """Build a coords dict purely from filenames `col_XXXX_row_XXXX*.jpg` +
    NCC overlap detection (or manual override). Median of detections that
    clear NCC>=0.5 becomes the uniform step; falls back to 20% with a clear
    warning when no pair clears the bar."""
    files = sorted(p for p in folder.iterdir() if TILE_RE.search(p.name))
    if not files:
        return None, None
    grid: dict[tuple[int, int], Path] = {}
    for f in files:
        m = TILE_RE.search(f.name)
        if m:
            grid[(int(m.group(1)), int(m.group(2)))] = f
    if not grid:
        return None, None
    with Image.open(files[0]) as im:
        tile_w, tile_h = im.size
    cols = sorted({c for c, _ in grid})
    rows = sorted({r for _, r in grid})

    # Confidence-required-by-overlap-size: tiny overlaps (under 10%) are
    # easy to fake by chance correlation between vignette-darkened edges,
    # so we demand stronger NCC for them. Larger overlaps have more pixels
    # contributing so a moderate NCC is reliable.
    def _accept(ow: float, q: float, dim: float) -> bool:
        frac = ow / dim
        if frac < 0.005 or frac > 0.65:
            return False
        if frac < 0.10:
            return q >= 0.80
        if frac < 0.20:
            return q >= 0.65
        return q >= NCC_MIN

    # Detection priority (each axis independent):
    #   manual override -> phase_cross_correlation (skimage, gold standard)
    #     refined by seam-as-signal in a tight window around the result
    #     -> strip-NCC (fallback) -> 20% default (last resort)
    # Phase correlation is robust on low-texture data because the FFT
    # peak ignores DC (lighting) and is dominated by structural content
    # however sparse. Seam-min is the user-eye proxy: pick the overlap
    # that minimises the actual visual artefact.
    def _detect_axis(axis: int, manual: int | None, dim: int) -> tuple[int | None, str]:
        if manual is not None:
            return int(manual), "manual"
        SAMPLE = 6
        # 1. ORB feature matching (cv2). Robust on low-texture data because
        #    descriptors discriminate where pixel-similarity (NCC, phase
        #    corr on raw) fails. Try ORB first; if it returns N>=3
        #    consistent detections, use those.
        orb_overlaps: list[int] = []; orb_qs: list[float] = []
        if axis == 0:
            for r in rows:
                if len(orb_overlaps) >= SAMPLE: break
                for c in cols[:-1]:
                    if (c, r) in grid and (c + 1, r) in grid:
                        res = _orb_pair_offset(grid[(c, r)], grid[(c + 1, r)], axis=0)
                        if res is None: continue
                        ov, _, q = res
                        if q >= 0.4 and 0.005 * dim < ov < 0.65 * dim:
                            orb_overlaps.append(ov); orb_qs.append(q)
                        if len(orb_overlaps) >= SAMPLE: break
        else:
            for c in cols:
                if len(orb_overlaps) >= SAMPLE: break
                for r in rows[:-1]:
                    if (c, r) in grid and (c, r + 1) in grid:
                        res = _orb_pair_offset(grid[(c, r)], grid[(c, r + 1)], axis=1)
                        if res is None: continue
                        ov, _, q = res
                        if q >= 0.4 and 0.005 * dim < ov < 0.65 * dim:
                            orb_overlaps.append(ov); orb_qs.append(q)
                        if len(orb_overlaps) >= SAMPLE: break
        if len(orb_overlaps) >= 2:
            return int(np.median(orb_overlaps)), (
                f"ORB ({len(orb_overlaps)} pairs, "
                f"median inlier-conf={float(np.median(orb_qs)):.2f})"
            )
        # 2. Phase correlation, sample several pairs, take median of
        #    high-quality detections.
        phase_overlaps: list[int] = []; phase_qs: list[float] = []
        if axis == 0:
            for r in rows:
                if len(phase_overlaps) >= SAMPLE: break
                for c in cols[:-1]:
                    if (c, r) in grid and (c + 1, r) in grid:
                        res = _phase_corr_pair(grid[(c, r)], grid[(c + 1, r)], axis=0)
                        if res is None: continue
                        ov, _, q = res
                        if q >= 0.0 and 0.005 * dim < ov < 0.65 * dim:
                            phase_overlaps.append(ov); phase_qs.append(q)
                        if len(phase_overlaps) >= SAMPLE: break
        else:
            for c in cols:
                if len(phase_overlaps) >= SAMPLE: break
                for r in rows[:-1]:
                    if (c, r) in grid and (c, r + 1) in grid:
                        res = _phase_corr_pair(grid[(c, r)], grid[(c, r + 1)], axis=1)
                        if res is None: continue
                        ov, _, q = res
                        if q >= 0.0 and 0.005 * dim < ov < 0.65 * dim:
                            phase_overlaps.append(ov); phase_qs.append(q)
                        if len(phase_overlaps) >= SAMPLE: break
        if phase_overlaps:
            initial = int(np.median(phase_overlaps))
            seam_refined = _detect_overlap_via_seam_min(
                grid, cols, rows, tile_w, tile_h, axis, log, initial_estimate=initial,
            )
            if seam_refined is not None:
                return seam_refined, (
                    f"phase_corr+seam ({len(phase_overlaps)} pairs, "
                    f"median quality={float(np.median(phase_qs)):.2f})"
                )
            return initial, (
                f"phase_corr ({len(phase_overlaps)} pairs, "
                f"median quality={float(np.median(phase_qs)):.2f})"
            )
        # 2. Seam-min from scratch (full sweep).
        seam_only = _detect_overlap_via_seam_min(
            grid, cols, rows, tile_w, tile_h, axis, log,
        )
        if seam_only is not None:
            return seam_only, "seam-min (no phase_corr)"
        # 3. NCC strip-scan (legacy).
        ncc_overlaps: list[int] = []; ncc_qs: list[float] = []
        if axis == 0:
            for r in rows:
                if len(ncc_overlaps) >= SAMPLE: break
                for c in cols[:-1]:
                    if (c, r) in grid and (c + 1, r) in grid:
                        res = _detect_pair_overlap(grid[(c, r)], grid[(c + 1, r)], axis=0)
                        if res is None: continue
                        ov, _, q = res
                        if _accept(ov, q, dim):
                            ncc_overlaps.append(ov); ncc_qs.append(q)
                        if len(ncc_overlaps) >= SAMPLE: break
        else:
            for c in cols:
                if len(ncc_overlaps) >= SAMPLE: break
                for r in rows[:-1]:
                    if (c, r) in grid and (c, r + 1) in grid:
                        res = _detect_pair_overlap(grid[(c, r)], grid[(c, r + 1)], axis=1)
                        if res is None: continue
                        ov, _, q = res
                        if _accept(ov, q, dim):
                            ncc_overlaps.append(ov); ncc_qs.append(q)
                        if len(ncc_overlaps) >= SAMPLE: break
        if ncc_overlaps:
            return int(np.median(ncc_overlaps)), (
                f"NCC ({len(ncc_overlaps)} pairs, median={float(np.median(ncc_qs)):.2f})"
            )
        return None, "FALLBACK"

    ox_use_o, ox_src = _detect_axis(0, manual_overlap_x, tile_w)
    oy_use_o, oy_src = _detect_axis(1, manual_overlap_y, tile_h)
    if ox_use_o is None:
        ox_use = int(tile_w * DEFAULT_OVERLAP_PCT)
        ox_src = f"FALLBACK {DEFAULT_OVERLAP_PCT*100:.0f}% (all detection methods failed; pass --overlap-x to override)"
    else:
        ox_use = ox_use_o
    if oy_use_o is None:
        oy_use = int(tile_h * DEFAULT_OVERLAP_PCT)
        oy_src = f"FALLBACK {DEFAULT_OVERLAP_PCT*100:.0f}% (all detection methods failed; pass --overlap-y to override)"
    else:
        oy_use = oy_use_o

    step_x = tile_w - ox_use
    step_y = tile_h - oy_use
    log.debug(f"  overlap_x = {ox_use}px ({ox_src})")
    log.debug(f"  overlap_y = {oy_use}px ({oy_src})")

    coords: dict[str, tuple[float, float]] = {}
    c0, r0 = cols[0], rows[0]
    for (c, r), f in grid.items():
        coords[f.name] = (float((c - c0) * step_x), float((r - r0) * step_y))
    return coords, f"auto-grid (tile {tile_w}x{tile_h}, step {step_x}x{step_y})"



def refine_per_tile_positions(
    folder: Path, coords_init: dict, log, ncc_min: float = 0.30,
    cross_axis_weight: float = 1.0,
    fast: bool = False,
    init_anchor: float = 0.02,
    grid_consistency: float = 0.1,
    final_refine: bool = False,
) -> tuple[dict, dict, list]:
    """Refine each tile's position by NCC on its overlap with each adjacent
    neighbour, then solve all positions globally via least-squares (tile 0
    pinned at origin). Recovers GigaMacro stage-drift jitter that any
    uniform grid cannot model. When applied on top of Fiji's
    TileConfiguration.registered.txt this is essentially a no-op (Fiji
    already did it); when applied on top of an auto-grid it provides the
    same per-tile registration Fiji's stitcher would compute."""
    # Pyramid base for ORB descriptor matching. Larger THUMB_LONG ->
    # more precise per-pair offset (each ORB integer pixel maps to fewer
    # source pixels), which directly reduces the sub-pixel residual that
    # otherwise shows as horizontal/vertical blur in feather-blended row/
    # col seams. 1500 keeps each thumbnail at ~2 MB grayscale and 4x more
    # compute than 768 -- worth it for the precision gain.
    THUMB_LONG = 1500
    name_path = [(f, folder / f) for f in coords_init if (folder / f).exists()]
    if len(name_path) < 2:
        return coords_init, {}, []
    with Image.open(name_path[0][1]) as im:
        full_w, full_h = im.size
    scale = max(1, int(min(full_w, full_h) / THUMB_LONG))
    tw_t = max(1, full_w // scale)
    th_t = max(1, full_h // scale)

    import cv2  # type: ignore
    # Disable OpenCV's internal OpenMP parallelism: we parallelise across
    # pairs ourselves with a Python thread pool, and OpenMP × ThreadPool
    # was oversubscribing the CPU (8 threads × N OpenMP workers each).
    cv2.setNumThreads(1)
    from concurrent.futures import ThreadPoolExecutor

    def _load_thumb(path):
        with Image.open(path) as im:
            return np.asarray(im.convert("L").resize((tw_t, th_t), LANCZOS), dtype=np.float32)

    # Parallel JPEG decode -- libjpeg-turbo releases the GIL so this scales
    # linearly with cores up to ~8.
    name_to_idx: dict[str, int] = {fname: i for i, (fname, _) in enumerate(name_path)}
    with ThreadPoolExecutor(max_workers=min(8, len(name_path))) as ex:
        arrs: list[np.ndarray] = list(ex.map(_load_thumb, [p for _, p in name_path]))

    # Cell-period detection: take the central tile, average a horizontal
    # and vertical strip into 1-D profiles, FFT them, pick the dominant
    # frequency in the wood-cell range (10-200 px at full-res). When the
    # phase-corr peak picker has multiple near-equal peaks one cell-period
    # apart, knowing the period lets us bound max_residual to inside one
    # period -- deterministic fix for the off-by-one-cell mode on
    # blur-asymmetric pairs. Fallback: None (no tightening).
    def _detect_cell_period(thumb: np.ndarray, axis: int, scale_factor: int) -> float | None:
        h, w = thumb.shape
        if axis == 0:
            strip = thumb[max(0, h // 2 - 50): h // 2 + 50, :]
            profile = strip.mean(axis=0)
        else:
            strip = thumb[:, max(0, w // 2 - 50): w // 2 + 50]
            profile = strip.mean(axis=1)
        # Detrend with a wide running mean so the FFT isn't dominated by DC
        # / vignette gradient.
        win = max(20, len(profile) // 30)
        kernel = np.ones(win) / win
        baseline = np.convolve(profile, kernel, mode="same")
        signal = profile - baseline
        if signal.std() < 0.5:
            return None
        F = np.abs(np.fft.rfft(signal))
        freqs = np.fft.rfftfreq(len(signal), d=1.0)
        # Wood cell rings: 10-200 px at FULL-RES; in thumbnail space that's
        # 10/scale - 200/scale px. Below 10/scale we're in noise, above
        # 200/scale we're in growth-ring territory (much rarer signal).
        lo_px = max(3, 10 / scale_factor)
        hi_px = max(lo_px + 1, 200 / scale_factor)
        valid = (freqs > 1.0 / hi_px) & (freqs < 1.0 / lo_px)
        if not valid.any():
            return None
        masked = np.where(valid, F, -np.inf)
        peak_idx = int(np.argmax(masked))
        if not np.isfinite(masked[peak_idx]) or freqs[peak_idx] <= 0:
            return None
        period_thumb = 1.0 / freqs[peak_idx]
        return float(period_thumb * scale_factor)

    centre_idx = len(arrs) // 2
    cp_x = _detect_cell_period(arrs[centre_idx], axis=0, scale_factor=scale)
    cp_y = _detect_cell_period(arrs[centre_idx], axis=1, scale_factor=scale)
    if cp_x is not None and cp_y is not None:
        cell_period_hint = float(min(cp_x, cp_y))
        log.debug(f"  cell period (full-res px): x≈{cp_x:.0f} y≈{cp_y:.0f} -> using {cell_period_hint:.0f} as phase-corr bound hint")
    elif cp_x is not None:
        cell_period_hint = float(cp_x)
        log.debug(f"  cell period (full-res px): x≈{cp_x:.0f} (y undetected) -> using {cell_period_hint:.0f}")
    elif cp_y is not None:
        cell_period_hint = float(cp_y)
        log.debug(f"  cell period (full-res px): y≈{cp_y:.0f} (x undetected) -> using {cell_period_hint:.0f}")
    else:
        cell_period_hint = None
        log.debug("  cell period: undetected (FFT returned no clear peak in 10-200 px range)")

    sharpness_raw: list[float] = []
    for thumb in arrs:
        # Per-tile sharpness: Laplacian variance over the chalk-mask (non-bright) region.
        mask_lap = thumb < 200
        if mask_lap.sum() < 100:
            sharpness_raw.append(1.0)
        else:
            # ddepth=CV_32F because thumb is float32; CV_64F output isn't
            # supported on float32 input by OpenCV's Laplacian filter.
            lap = cv2.Laplacian(thumb, cv2.CV_32F)
            sharpness_raw.append(float(lap[mask_lap].var()))
    # Normalise sharpness into a [0.25, 1.0] weight: blurriest tile -> 0.25,
    # sharpest -> 1.0. Floor of 0.25 so a blurry tile still contributes
    # something; otherwise an isolated blurry tile would float free.
    sharp_arr = np.array(sharpness_raw, dtype=np.float64)
    s_lo = float(np.percentile(sharp_arr, 10))
    s_hi = float(np.percentile(sharp_arr, 90))
    if s_hi - s_lo < 1e-3:
        tile_sharp_w = np.ones(len(sharp_arr), dtype=np.float64)
    else:
        norm = (sharp_arr - s_lo) / (s_hi - s_lo)
        tile_sharp_w = np.clip(0.25 + 0.75 * norm, 0.25, 1.0)

    # Low-content (essentially-empty) tile detection. Specimens with the
    # wood disc smaller than the tile-grid bounding box have border /
    # corner tiles that are pure white background -- ORB has nothing to
    # lock onto, but the macro DoG bandpass can still produce a spurious
    # "lock" on JPEG noise / vignette artefacts. Those bad measurements
    # then drag the lstsq toward wrong positions. Better path: detect
    # these tiles up front, skip matching entirely for any pair that
    # touches one, and let init_anchor + grid_consistency snap the tile
    # to its nominal grid position.
    #
    # Conjoint test (both must hold): tile.std() < 5 (uniform bright
    # field, JPEG-noise floor is ~3) AND chalk-mask < 0.5%. Either alone
    # is too aggressive: e.g. CMB 213.01 has border tiles with only ~3%
    # chalk-mask (a sliver of bark) where ORB still gets q=1.0 matches;
    # those need to stay in the pipeline. Truly empty tiles satisfy
    # both bounds easily.
    LOW_CONTENT_STD = 5.0
    LOW_CONTENT_FRAC = 0.005
    low_content: set[int] = set()
    for i, thumb in enumerate(arrs):
        if float(thumb.std()) < LOW_CONTENT_STD:
            frac = float((thumb < 200).sum()) / float(thumb.size)
            if frac < LOW_CONTENT_FRAC:
                low_content.add(i)
    if low_content:
        log(f"  low-content tiles: {len(low_content)}/{len(arrs)} (uniform bright field -> pinned to nominal grid)")
        log.debug(f"    indices: {sorted(low_content)}")

    # Pair filter: only 4-connected neighbours (col differs by 1 OR row by 1,
    # never both, never further). Diagonal & long-distance pairs have tiny
    # overlap and frequently produce ambiguous NCC peaks that propagate
    # through the global solve as runaway positions. Adjacent-only is what
    # microscopy stitchers (Fiji included) actually use.
    def is_adjacent(xa: float, ya: float, xb: float, yb: float) -> bool:
        # Two tiles are 4-connected if their displacement is roughly
        # one tile-step in ONE axis and small in the other. The "small
        # in the other" bound (half-tile) prevents diagonal pairs. The
        # "in-axis" bound has to be > 1.0×tile because for low-overlap
        # data (e.g. 4% overlap) the step is ~96% of tile width and
        # legitimate inter-column pairs would otherwise be rejected.
        # Going up to 1.2× covers everything realistic; diagonals are
        # still rejected by the cross-axis bound.
        col_aligned = abs(yb - ya) < full_h * 0.5 and abs(xb - xa) < full_w * 1.2
        row_aligned = abs(xb - xa) < full_w * 0.5 and abs(yb - ya) < full_h * 1.2
        return col_aligned or row_aligned

    pair_offsets: list[tuple[int, int, float, float, float]] = []
    # Each patch_records[k] is (ia, ib, [(xa_full, ya_full, xb_full, yb_full, ncc), ...])
    # Patch coords are in FULL-RES tile-local pixels (already multiplied by scale).
    patch_records: list[tuple[int, int, list[tuple[float, float, float, float, float]]]] = []
    # Shared full-res tile cache for the whole pair-refinement pass. Stored
    # as uint8 (~36 MB / tile at 6000²); the phase-corr passes promote the
    # cropped overlap slice to float32. Float32 caching would 4x this and
    # OOM on big mosaics.
    full_res_cache: dict[str, np.ndarray] = {}
    cache_lock = threading.Lock()
    items = list(coords_init.items())
    coarse_radius_full = max(50, int(min(full_w, full_h) * 0.05))

    # Pass 1 (macro pre-pass): for every adjacent pair, run phase
    # correlation on macro-bandpassed thumbnails. The DoG bandpass kills
    # the cell-period signal AND the slow vignette/illumination
    # gradient, leaving only macro features (bark, heartwood boundary,
    # disc outline) to drive the FFT peak. Output replaces the nominal
    # stage step as the ORB seed -- ORB's tighter 0.7×cell_period window
    # then sits *around the right answer* instead of around the
    # (possibly cell-period-wrong) nominal step. Result also stored as
    # a fallback offset for pairs where ORB+ECC fail to clear ncc_min.
    coarse_radius_t_default = max(3, coarse_radius_full // scale)
    cell_period_t = (cell_period_hint / scale) if cell_period_hint else None
    macro_seeds: dict[tuple[int, int], tuple[float, float, float]] = {}
    # Per-tile bandpass cache: each tile is in 2-4 pairs, so doing the
    # gaussian_filter inside the per-pair function costs 2-4× extra.
    # Precompute once per tile in parallel and reuse per pair. With
    # σ_hi up to 4×cell_period (~120 px in thumb), each blur is
    # ~1-2s; caching turns 230s of refine back into ~15s.
    arrs_band: list[np.ndarray | None] = [None] * len(arrs)
    if cell_period_t is not None:
        from concurrent.futures import ThreadPoolExecutor as _BPP
        def _bp(i: int) -> tuple[int, np.ndarray]:
            return i, _macro_bandpass(arrs[i], cell_period_t)
        with _BPP(max_workers=min(8, len(arrs))) as ex:
            for i, banded in ex.map(_bp, range(len(arrs))):
                arrs_band[i] = banded
    pair_tasks: list[tuple[int, int, float, float, float]] = []
    n_macro_locked = 0
    n_skipped_low_content = 0
    for ka, (fa, (xa, ya)) in enumerate(items):
        if fa not in name_to_idx: continue
        ia = name_to_idx[fa]
        for kb in range(ka + 1, len(items)):
            fb, (xb, yb) = items[kb]
            if fb not in name_to_idx: continue
            ib = name_to_idx[fb]
            if not is_adjacent(xa, ya, xb, yb):
                continue
            # Mode A: skip pairs touching a low-content tile -- ORB has no
            # features and the DoG bandpass can spuriously "lock" on JPEG
            # noise. Pin via init_anchor + grid_consistency instead.
            if ia in low_content or ib in low_content:
                n_skipped_low_content += 1
                continue
            nominal_dx_t = (xb - xa) / scale
            nominal_dy_t = (yb - ya) / scale
            seed_dx_t, seed_dy_t = nominal_dx_t, nominal_dy_t
            # Default ORB search radius: full coarse-default (~5 % of tile
            # dim, typically 100-150 thumb-px). Sparse-content specimens
            # like CMB 213.01 need this width because per-tile stage drift
            # easily exceeds one cell_period and the cell-period-tight
            # bound below would lock ORB out of the correct inlier cluster.
            search_t = float(coarse_radius_t_default)
            ab_a = arrs_band[ia]; ab_b = arrs_band[ib]
            if cell_period_t is not None and ab_a is not None and ab_b is not None:
                macro = _macro_seed_offset(
                    ab_a, ab_b,
                    nominal_dx_t, nominal_dy_t,
                    float(coarse_radius_t_default),
                )
                # Macro sanity check: the FFT-on-DoG-bandpass approach
                # CAN produce high-confidence wrong locks on certain
                # content patterns (typically tile-edges where the macro
                # FFT energy is dominated by a feature that aligns at a
                # different offset than the actual specimen content).
                # Verified case: CMB 213.01 c3_r1→c4_r1 had macro
                # mconf=1.0 with dx=6186 vs nominal=5766 (420 px / 2.2 ×
                # cell_period off). With mconf>0.3 the bad seed replaces
                # nominal AND tightens ORB's search to ±0.7 × cell_period,
                # so ORB locks near the wrong macro position instead of
                # finding the truth. Reject macro locks that disagree
                # with the nominal stage step by more than 1.5 ×
                # cell_period -- a legitimate macro lock should be close
                # to nominal for any well-calibrated stage.
                if macro is not None:
                    # Sanity check uses the same dual signature as the
                    # post-lstsq outlier filter:
                    #   (a) off-by-cell-period: |diff| ≈ N × cell_period
                    #       within ±20% (N≥1).
                    #   (b) gross: |diff| > 1.5 × cell_period.
                    # Either signature → reject. A legitimate macro
                    # lock should be within ~0.3 × cell_period of the
                    # nominal stage step on a calibrated stage.
                    cph_t = float(cell_period_t)
                    diff_dx = abs(macro[0] - nominal_dx_t)
                    diff_dy = abs(macro[1] - nominal_dy_t)
                    def _bad(d: float) -> bool:
                        # Macro is the seed for ORB; a legitimate lock on
                        # a calibrated microscopy stage should differ from
                        # nominal by at most a few thumb-pixels of stage
                        # jitter. Anything >0.7 × cell_period is suspect
                        # (covers both 1×CP off-by-cell failures and the
                        # in-between zone like CMB 213.01's c3_r1→c4_r1
                        # which landed at 1.45×CP — between exact multiples
                        # but still way too far for a real macro lock).
                        return d > 0.7 * cph_t
                    if _bad(diff_dx) or _bad(diff_dy):
                        macro = None  # reject -- treat as no macro lock
                if macro is not None:
                    # Store EVERY macro result -- the ORB-failure fallback
                    # in _process_pair uses lower-confidence locks too.
                    macro_seeds[(ia, ib)] = macro
                    mconf = macro[2]
                    if mconf > 0.3:
                        # Confident macro lock: trust the seed and tighten
                        # ORB to ±0.7 × cell_period (improvement 2). This
                        # is the off-by-cell-period guard that fixed
                        # CMB 105.07: ORB can no longer reach an
                        # alternate inlier cluster one cell-ring away
                        # because the search window doesn't span that
                        # far. Only safe to tighten when the seed itself
                        # is reliable -- weak/absent macro keeps the wide
                        # default (sparse-content data needs it).
                        seed_dx_t, seed_dy_t, _mc = macro
                        n_macro_locked += 1
                        search_t = float(max(20.0, min(coarse_radius_t_default, 0.7 * cell_period_t)))
                    elif mconf > 0.1:
                        # Weak but sanity-checked macro lock: use as seed
                        # but DO NOT tighten the ORB search radius. The
                        # seed may pull ORB to a slightly better inlier
                        # cluster than nominal would (pf_last case for
                        # CNB 213.03 A c2_r2→c3_r2: weak macro seeded
                        # ORB to the correct cluster, nominal seed
                        # pulled it 19 px off). Wide search means ORB
                        # can still find the right cluster regardless.
                        seed_dx_t, seed_dy_t, _mc = macro
            pair_tasks.append((ia, ib, seed_dx_t, seed_dy_t, search_t))
    if n_skipped_low_content:
        log.debug(f"  skipped {n_skipped_low_content} pairs touching low-content tiles")
    if cell_period_t is not None:
        log.debug(f"  macro pre-pass: {n_macro_locked}/{len(pair_tasks)} pairs locked confidently (+{len(macro_seeds)-n_macro_locked} weak), cell period {cell_period_hint:.0f}px")

    def _cache_get(fname: str) -> np.ndarray | None:
        # Double-checked-lock pattern. Hot path: read without lock. If
        # missing, take lock, re-check, load.
        cached = full_res_cache.get(fname)
        if cached is not None:
            return cached
        with cache_lock:
            cached = full_res_cache.get(fname)
            if cached is not None:
                return cached
            try:
                with Image.open(folder / fname) as im:
                    # uint8 grayscale -- 4x less RAM than float32. Phase-corr
                    # functions promote the cropped overlap slice to float32.
                    arr = np.asarray(im.convert("L"))
            except Exception:
                return None
            full_res_cache[fname] = arr
            return arr

    # --fast: lower ECC convergence (D) and skip the phase-corr consensus
    # passes (C) when ORB returns a high-confidence match. ORB's confidence
    # is an inlier-fraction proxy; >= 0.8 means many independent feature
    # correspondences voted for the same translation, in which case the
    # phase-corr cross-check rarely changes the answer.
    ecc_max_iter = 50 if fast else 200
    ecc_eps = 1e-4 if fast else 1e-6
    fast_phase_corr_skip_q = 0.8

    # Per-pair worker. cv2's findTransformECC and matchTemplate release
    # the GIL during compute (OpenMP-parallel internally) and PIL's JPEG
    # decoder also releases it, so threads scale across cores well.
    # multiprocessing.Pool would force re-loading thumbnails + tiles in
    # each worker (no shared memory) -- threads share `arrs`, the cache,
    # and `tile_sharp_w` directly.
    def _process_pair(task):
        ia_, ib_, ex_dx_t_, ex_dy_t_, search_t_ = task
        t_orb = time.perf_counter()
        dx_t, dy_t, q = _orb_refine_pair_offset(
            arrs[ia_], arrs[ib_], ex_dx_t_, ex_dy_t_,
            search_radius_full=search_t_,
            ecc_max_iter=ecc_max_iter,
            ecc_eps=ecc_eps,
        )
        ncc_was_used = False
        if q < ncc_min:
            dx_t, dy_t, q = _refine_pair_offset(
                arrs[ia_], arrs[ib_], ex_dx_t_, ex_dy_t_, int(search_t_),
            )
            ncc_was_used = True
        # Detect null-measurement: when ORB returned the seed unchanged
        # (no inliers found) AND the NCC fallback only just cleared the
        # ncc_min floor, the offset is just the seed value -- not a real
        # measurement. Feeding this to the lstsq anchors the pair to
        # the (possibly wrong) seed; better to drop and let neighbouring
        # constraints determine its position.
        seed_returned = (
            abs(dx_t - ex_dx_t_) < 1.0
            and abs(dy_t - ex_dy_t_) < 1.0
            and q <= ncc_min + 1e-3
        )
        # NCC-fallback sanity check. _refine_pair_offset can return a
        # spurious peak on overlaps that are mostly background (e.g.
        # wood-disc-edge tiles where one side is content-rich and the
        # other is uniform). The peak might satisfy ncc_min but be 1+
        # cell-period off from truth. Verified case: CMB 213.01
        # c3_r1→c4_r1 — ORB returns q=0 (no inliers in low-content
        # overlap), NCC fallback returns dx=5478 (= 288 px / 1.5 ×
        # cell_period off from nominal=5766) at q=0.85. Drop such
        # results so downstream isn't fed a wrong measurement.
        if ncc_was_used and cell_period_t is not None:
            # Only sanity-check the NCC fallback path. ORB results are
            # not checked here: a high-q ORB can legitimately disagree
            # with the (possibly macro-replaced) seed by more than
            # 0.7 × cell_period when the macro lock itself was slightly
            # off but still passed sanity. ORB's descriptor-inlier
            # consensus is the more trustworthy signal in that case.
            ncc_diff_dx = abs(dx_t - ex_dx_t_)
            ncc_diff_dy = abs(dy_t - ex_dy_t_)
            ncc_th = 0.7 * cell_period_t
            if ncc_diff_dx > ncc_th or ncc_diff_dy > ncc_th:
                q = 0.0
        # Macro-seed fallback: prefer macro phase-corr over a null
        # measurement OR over a sub-threshold ORB+NCC result. Threshold
        # 0.1 (was 0.3) so weak-but-present macro locks rescue pairs
        # that ORB couldn't handle (sparse texture, narrow overlap).
        if (q < ncc_min or seed_returned) and (ia_, ib_) in macro_seeds:
            mseed_dx_t, mseed_dy_t, mconf = macro_seeds[(ia_, ib_)]
            if mconf > 0.1:
                dx_t, dy_t = mseed_dx_t, mseed_dy_t
                # Treat macro confidence as pair quality. Scale so a
                # confident macro lock (mconf=0.5+) clears ncc_min.
                q = max(ncc_min if mconf >= 0.3 else mconf, mconf)
                seed_returned = False  # macro replaced it with real data
        t_orb = time.perf_counter() - t_orb
        if q < ncc_min or seed_returned:
            return None
        orb_dx = dx_t * scale
        orb_dy = dy_t * scale
        dx_full = orb_dx
        dy_full = orb_dy
        corr = (0.0, 0.0)
        # 3-way consensus: ORB, standard phase correlation, edge phase
        # correlation. Standard PC and edge PC are computed from the
        # ORB seed. We pick the answer that has 2-of-3 agreement, or
        # fall back to ORB-only when none agree.
        skip_phase_corr = fast and q >= fast_phase_corr_skip_q
        votes: list[tuple[float, float, str]] = [(orb_dx, orb_dy, "orb")]
        # Per-method offsets recorded for the QA sidecar (M1) so seam_qa can
        # tell which method drifted on a flagged pair.
        pc_dx_v: float | None = None
        pc_dy_v: float | None = None
        edge_dx_v: float | None = None
        edge_dy_v: float | None = None
        # CC-peak top1/top2 ratio from standard phase corr (M2). 1.0 = fully
        # ambiguous (off-by-cell risk); large = unambiguous. Used as a
        # multiplicative weight in the global lstsq.
        pc_peak_ratio: float | None = None
        t_pc = 0.0
        t_edge = 0.0
        if not skip_phase_corr:
            a_full = _cache_get(name_path[ia_][0])
            b_full = _cache_get(name_path[ib_][0])
            if a_full is not None and b_full is not None:
                _t = time.perf_counter()
                c1 = _phase_corr_correction(
                    a_full, b_full, orb_dx, orb_dy,
                    cell_period_hint=cell_period_hint,
                )
                t_pc = time.perf_counter() - _t
                if c1 is not None:
                    pc_dx_v = orb_dx + c1[0]
                    pc_dy_v = orb_dy + c1[1]
                    pc_peak_ratio = float(c1[2])
                    votes.append((pc_dx_v, pc_dy_v, "pc"))
                _t = time.perf_counter()
                c2 = _edge_phase_corr_correction(a_full, b_full, orb_dx, orb_dy)
                t_edge = time.perf_counter() - _t
                if c2 is not None:
                    edge_dx_v = orb_dx + c2[0]
                    edge_dy_v = orb_dy + c2[1]
                    votes.append((edge_dx_v, edge_dy_v, "edge"))
        # Pairwise distances among votes; cluster within 5 px.
        AGREE = 5.0
        chosen_dx, chosen_dy = orb_dx, orb_dy
        if len(votes) >= 2:
            best_cluster: list[tuple[float, float, str]] = []
            for i in range(len(votes)):
                cluster = [votes[i]]
                for j in range(len(votes)):
                    if j == i:
                        continue
                    d = float(np.hypot(votes[i][0] - votes[j][0], votes[i][1] - votes[j][1]))
                    if d <= AGREE:
                        cluster.append(votes[j])
                if len(cluster) > len(best_cluster):
                    best_cluster = cluster
            if len(best_cluster) >= 2:
                # Median of the agreeing votes
                xs = sorted(v[0] for v in best_cluster)
                ys = sorted(v[1] for v in best_cluster)
                mid = len(xs) // 2
                chosen_dx = xs[mid] if len(xs) % 2 else 0.5 * (xs[mid - 1] + xs[mid])
                chosen_dy = ys[mid] if len(ys) % 2 else 0.5 * (ys[mid - 1] + ys[mid])
            # else: no consensus — keep ORB-only
        dx_full = chosen_dx
        dy_full = chosen_dy
        corr = (chosen_dx - orb_dx, chosen_dy - orb_dy)
        t_patches = time.perf_counter()
        patches_t = _measure_pair_patches(
            arrs[ia_], arrs[ib_], dx_t, dy_t, n_patches_along=4,
        )
        t_patches = time.perf_counter() - t_patches
        patches_full = [
            (xa_t * scale, ya_t * scale, xb_t * scale, yb_t * scale, ncc)
            for (xa_t, ya_t, xb_t, yb_t, ncc) in (patches_t or [])
        ]
        # Macro pre-pass record for QA: which pairs got a macro lock,
        # at what confidence, and what offset it produced. seam_qa can
        # cross-reference these against its FFT-CC ground truth to
        # validate the macro pass on real data.
        macro_info = macro_seeds.get((ia_, ib_))
        if macro_info is not None:
            macro_dx_full = macro_info[0] * scale
            macro_dy_full = macro_info[1] * scale
            macro_conf = float(macro_info[2])
        else:
            macro_dx_full = None
            macro_dy_full = None
            macro_conf = None
        return {
            "ia": ia_, "ib": ib_,
            "dx": dx_full, "dy": dy_full, "q": q,
            "patches": patches_full,
            "orb_dx": orb_dx, "orb_dy": orb_dy,
            "pc_dx": pc_dx_v, "pc_dy": pc_dy_v,
            "edge_dx": edge_dx_v, "edge_dy": edge_dy_v,
            "macro_dx": macro_dx_full, "macro_dy": macro_dy_full,
            "macro_conf": macro_conf,
            "pc_peak_ratio": pc_peak_ratio,
            "corr_dx": corr[0], "corr_dy": corr[1],
            "t_orb": t_orb, "t_pc": t_pc, "t_edge": t_edge,
            "t_patches": t_patches,
        }

    # Worker count: per-pair refine is roughly half ECC compute (CPU,
    # GIL released), half I/O (PIL decode, also GIL released). Both
    # benefit from threading; cap at min(8, n_pairs) so we don't spawn
    # more workers than work.
    n_workers = min(8, max(1, len(pair_tasks)))
    from concurrent.futures import ThreadPoolExecutor, as_completed
    bar = ProgressBar(len(pair_tasks), prefix="refine")
    try:
        if n_workers > 1 and len(pair_tasks) > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                # submit + as_completed so the bar advances on each
                # finish; order doesn't matter for the downstream solver
                # (results feed pair_offsets / patch_records lists).
                futs = [ex.submit(_process_pair, t) for t in pair_tasks]
                results = []
                for fut in as_completed(futs):
                    results.append(fut.result())
                    bar.update()
        else:
            results = []
            for t in pair_tasks:
                results.append(_process_pair(t))
                bar.update()
    finally:
        bar.close()

    # Collect per-pair diagnostics: how much did phase-corr disagree
    # with ORB? Pairs with large disagreement are where the two
    # algorithms picked different CC peaks; the user-visible misalignment
    # likely lives on those pairs.
    diagnostics: list[tuple[float, str]] = []  # (disagreement_px, description)
    name_by_idx = {i: n for n, i in name_to_idx.items()}
    # Per-pair full record indexed for the M1 sidecar dump (keyed by
    # (ia, ib)). Survives the residual-rejection iteration below: we
    # still want to surface methods that *contributed* the pair even if
    # the pair gets dropped, so seam_qa can investigate dropped pairs.
    pair_method_records: dict[tuple[int, int], dict] = {}
    # Per-pair timing samples for S2 breakdown.
    t_orb_samples: list[float] = []
    t_pc_samples: list[float] = []
    t_edge_samples: list[float] = []
    t_patches_samples: list[float] = []
    slowest = (0.0, "")
    # Per-pair CC-peak ratio for M2 lstsq weight (None => 1.0 fallback).
    pair_peak_ratio: dict[tuple[int, int], float] = {}
    for r in results:
        if r is None:
            continue
        ia = r["ia"]; ib = r["ib"]
        pair_offsets.append((ia, ib, r["dx"], r["dy"], r["q"]))
        if r["patches"]:
            patch_records.append((ia, ib, r["patches"]))
        # Per-pair record for the QA sidecar (M1).
        pair_method_records[(ia, ib)] = {
            "orb_dx": float(r["orb_dx"]), "orb_dy": float(r["orb_dy"]),
            "pc_dx": (None if r["pc_dx"] is None else float(r["pc_dx"])),
            "pc_dy": (None if r["pc_dy"] is None else float(r["pc_dy"])),
            "edge_dx": (None if r["edge_dx"] is None else float(r["edge_dx"])),
            "edge_dy": (None if r["edge_dy"] is None else float(r["edge_dy"])),
            "macro_dx": (None if r["macro_dx"] is None else float(r["macro_dx"])),
            "macro_dy": (None if r["macro_dy"] is None else float(r["macro_dy"])),
            "macro_conf": (None if r["macro_conf"] is None else float(r["macro_conf"])),
            "pc_peak_ratio": (None if r["pc_peak_ratio"] is None else float(r["pc_peak_ratio"])),
            "chosen_dx": float(r["dx"]), "chosen_dy": float(r["dy"]),
        }
        if r["pc_peak_ratio"] is not None:
            pair_peak_ratio[(ia, ib)] = float(r["pc_peak_ratio"])
        # Disagreement = magnitude of phase-corr correction
        disagree = float(np.hypot(r["corr_dx"], r["corr_dy"]))
        if disagree > 5.0:
            diagnostics.append((
                disagree,
                f"{name_by_idx[ia][:14]}→{name_by_idx[ib][:14]} "
                f"ORB=({r['orb_dx']:.0f},{r['orb_dy']:.0f}) "
                f"PC corr=({r['corr_dx']:+.1f},{r['corr_dy']:+.1f})"
            ))
        # Timing samples
        t_orb_samples.append(r["t_orb"])
        if r["t_pc"] > 0: t_pc_samples.append(r["t_pc"])
        if r["t_edge"] > 0: t_edge_samples.append(r["t_edge"])
        t_patches_samples.append(r["t_patches"])
        total_pair = r["t_orb"] + r["t_pc"] + r["t_edge"] + r["t_patches"]
        if total_pair > slowest[0]:
            slowest = (total_pair, f"{name_by_idx[ia][:14]}→{name_by_idx[ib][:14]} orb={r['t_orb']:.2f}s pc={r['t_pc']:.2f}s edge={r['t_edge']:.2f}s patches={r['t_patches']:.2f}s")
    diagnostics.sort(key=lambda t: -t[0])
    for disagree, desc in diagnostics[:5]:
        log.debug(f"  ORB↔PC diverge {disagree:.1f}px: {desc}")

    # S2: per-pair timing breakdown -- detailed, only useful when tuning
    # the algorithm; gated to verbose.
    def _t_summary(label: str, samples: list[float]) -> str:
        if not samples:
            return f"{label}=n/a"
        a = np.asarray(samples)
        return (f"{label} med={1000*float(np.median(a)):.0f}ms "
                f"p90={1000*float(np.percentile(a, 90)):.0f}ms "
                f"max={1000*float(a.max()):.0f}ms")
    log.debug("  refine breakdown: " + "  ".join([
        _t_summary("orb+ecc", t_orb_samples),
        _t_summary("pc", t_pc_samples),
        _t_summary("edge_pc", t_edge_samples),
        _t_summary("patches", t_patches_samples),
    ]))
    if slowest[1]:
        log.debug(f"  slowest pair: {slowest[1]}")

    # Improvement 1: row/col-median outlier filter, off-by-cell detector.
    # Group V-pairs by row (column-step measurements within a single
    # row), H-pairs by column (row-step within a single column). The
    # median dominant-axis offset per group is robust to a few outliers.
    #
    # Filter rule: drop pairs whose deviation from the group median is
    # APPROXIMATELY AN INTEGER MULTIPLE OF CELL_PERIOD. That's the
    # signature of an off-by-cell-period failure (ORB locked onto an
    # alternate inlier cluster shifted by exactly N × cell_period). The
    # earlier confidence-gated rule (drop if q < 0.5 + dev > 0.5
    # cell_period) had it backwards: off-by-cell failures usually have
    # q=1.0 (many inliers in the wrong cluster), so q-gating kept the
    # bad pairs and dropped good low-q ones.
    #
    # Genuine large drift (oblique chalk lines, splits crossing the
    # tile diagonally) has arbitrary deviation, not a clean cell-period
    # multiple, and is preserved.
    if cell_period_hint is not None and pair_offsets:
        _RE_GRID = re.compile(r"col_(\d+)_row_(\d+)", re.IGNORECASE)
        _grid: dict[int, tuple[int, int]] = {}
        for fname, idx in name_to_idx.items():
            m = _RE_GRID.search(fname)
            if m:
                _grid[idx] = (int(m.group(1)), int(m.group(2)))
        v_by_row: dict[int, list[int]] = {}
        h_by_col: dict[int, list[int]] = {}
        for k, (ia, ib, dx, dy, _qq) in enumerate(pair_offsets):
            if ia not in _grid or ib not in _grid:
                continue
            ca, ra = _grid[ia]; cb, rb = _grid[ib]
            if ra == rb and abs(cb - ca) == 1:
                v_by_row.setdefault(ra, []).append(k)
            elif ca == cb and abs(rb - ra) == 1:
                h_by_col.setdefault(ca, []).append(k)
        OUTLIER_TH = 0.5 * float(cell_period_hint)
        GROSS_TH = 1.5 * float(cell_period_hint)
        # Two outlier signatures we drop:
        #   (a) Off-by-cell-period: |dev| ≈ N × cell_period within ±20%.
        #       ORB locked onto a wrong inlier cluster shifted by exactly
        #       one or more cell-periods. Classic CMB 105.07 failure.
        #   (b) Gross outlier: |dev| > 1.5 × cell_period AND not near a
        #       clean multiple. ORB matched on noise / wrong content.
        #       Verified case: CMB 213.01 col_5_4→col_6_4 had dx=5466
        #       while row median was ~5750 (dev=-284, cell_period=188,
        #       284/188=1.51 — exactly between 1 and 2 multiples, so
        #       not "off-by-cell" in the strict sense, but also not a
        #       legitimate measurement: ORB matched on background noise
        #       and the resulting bad pair pulled col_6_r4 hundreds of
        #       pixels off in the lstsq).
        # Genuine oblique drift (chalk lines, splits) has |dev| typically
        # < 0.5 × cell_period because the column-step is unchanged by
        # oblique features — they provide features for ORB without
        # shifting the dominant axis. 1.5 × cell_period leaves wide
        # margin for non-pathological measurements.
        CELL_TOL = 0.20

        def _is_off_by_cell(deviation: float) -> bool:
            n = abs(deviation) / float(cell_period_hint)
            nearest = round(n)
            return nearest >= 1 and abs(n - nearest) < CELL_TOL

        def _is_outlier(deviation: float) -> bool:
            ad = abs(deviation)
            if ad <= OUTLIER_TH:
                return False
            return _is_off_by_cell(deviation) or ad > GROSS_TH

        outlier_set: set[int] = set()
        outlier_descs: list[str] = []
        for r, ks in v_by_row.items():
            if len(ks) < 3:
                continue
            dxs = [pair_offsets[k][2] for k in ks]
            med = float(np.median(dxs))
            for k in ks:
                ia, ib, dx, dy, qq = pair_offsets[k]
                dev = dx - med
                if _is_outlier(dev):
                    outlier_set.add(k)
                    outlier_descs.append(
                        f"V-row{r} {name_by_idx[ia][:14]}→{name_by_idx[ib][:14]} "
                        f"dx={dx:.0f} (median {med:.0f}, dev {dev:+.0f}≈{dev/cell_period_hint:+.1f}×CP)"
                    )
        for c, ks in h_by_col.items():
            if len(ks) < 3:
                continue
            dys = [pair_offsets[k][3] for k in ks]
            med = float(np.median(dys))
            for k in ks:
                ia, ib, dx, dy, qq = pair_offsets[k]
                dev = dy - med
                if _is_outlier(dev):
                    outlier_set.add(k)
                    outlier_descs.append(
                        f"H-col{c} {name_by_idx[ia][:14]}→{name_by_idx[ib][:14]} "
                        f"dy={dy:.0f} (median {med:.0f}, dev {dev:+.0f}≈{dev/cell_period_hint:+.1f}×CP)"
                    )
        if outlier_set:
            log(f"  outlier filter: dropped {len(outlier_set)}/{len(pair_offsets)} pairs (off-by-cell-period or |dev|>1.5×{cell_period_hint:.0f}px)")
            for d in outlier_descs[:5]:
                log.debug(f"    {d}")
            if len(outlier_descs) > 5:
                log.debug(f"    ... +{len(outlier_descs)-5} more")
            dropped_keys = {(pair_offsets[k][0], pair_offsets[k][1]) for k in outlier_set}
            pair_offsets = [p for k, p in enumerate(pair_offsets) if k not in outlier_set]
            patch_records = [pr for pr in patch_records if (pr[0], pr[1]) not in dropped_keys]

    if not pair_offsets:
        log("  per-pair refine: no pairs cleared NCC -- keeping initial coords")
        return coords_init, {}, []

    n = len(name_path)
    # L2 anchor of solved tile positions to the auto-grid init coords.
    # Old default 0.001 was "very weak", letting per-pair noise drive
    # large dy/dx drifts away from the (uniform-grid) init -- visible
    # as diagonal seam misalignments where the cross-axis component
    # accumulates across columns/rows. 0.02 is ~20× stronger; per-tile
    # drifts under ~50 px stay essentially free, but accumulated drift
    # beyond that pays a quadratic penalty that pulls back toward init.
    # CLI: --init-anchor (lower for high-drift stages, higher to pin
    # tiles closer to the nominal step).
    REG_W = float(init_anchor)
    REG_S = 1.0    # stronger reg on scale -- pull s_i to 1.0 unless many
                   # consistent patch constraints say otherwise. Scale
                   # corrections should only kick in when the data really
                   # demands it (CMB-style zoom mismatch in the overlap).
    PIN_W = 100.0
    GRID_W = float(grid_consistency)
    init_pos = np.zeros((n, 2), dtype=np.float64)
    for fname, xy in coords_init.items():
        if fname in name_to_idx:
            init_pos[name_to_idx[fname]] = xy

    # Group tile indices by row and by column from filename. Rigid grid
    # stages (GigaMacro et al.) move discrete X / Y steps, so within a
    # row every tile shares y0 and within a column every tile shares x0.
    # We encode this as soft constraints: y_i ≈ y_j for (i, j) adjacent
    # in the same row, x_i ≈ x_j for adjacent in the same column,
    # weighted by GRID_W. Real per-tile drift from stage imperfection
    # is still allowed (not pinned) but pays a quadratic penalty,
    # which prevents per-pair noise from accumulating into large
    # cross-axis drifts visible as diagonal seam steps.
    _GRID_RE = re.compile(r"col_(\d+)_row_(\d+)", re.IGNORECASE)
    tile_grid: dict[int, tuple[int, int]] = {}
    for fname, idx in name_to_idx.items():
        m = _GRID_RE.search(fname)
        if m:
            tile_grid[idx] = (int(m.group(1)), int(m.group(2)))
    tiles_by_row: dict[int, list[int]] = {}
    tiles_by_col: dict[int, list[int]] = {}
    for idx, (c, r) in tile_grid.items():
        # Exclude low-content tiles from grid_consistency chains. Those
        # tiles are anchored to their nominal grid position by init_anchor
        # (no per-pair measurements), and chaining them into the row/col
        # consistency constraint propagates that hard pin to every other
        # tile in the row/column -- forcing whole columns flat to grid
        # even when their wood-content tiles have measured drift. Drop
        # them from the chain so the column can express its real x-drift.
        if idx in low_content:
            continue
        tiles_by_row.setdefault(r, []).append(idx)
        tiles_by_col.setdefault(c, []).append(idx)
    # Sort each group by the OTHER axis (col-index for rows, row-index
    # for cols) so "adjacent in row" means consecutive columns -- that
    # gives N-1 chain constraints per row instead of all N(N-1)/2 pairs.
    # The chain transitively pins the whole row/col together with linear
    # rather than quadratic constraint count.
    for r, lst in tiles_by_row.items():
        lst.sort(key=lambda i: tile_grid[i][0])
    for c, lst in tiles_by_col.items():
        lst.sort(key=lambda i: tile_grid[i][1])
    n_grid_rows_y = sum(max(0, len(lst) - 1) for lst in tiles_by_row.values())
    n_grid_cols_x = sum(max(0, len(lst) - 1) for lst in tiles_by_col.values())
    n_grid_total = n_grid_rows_y + n_grid_cols_x
    if n_grid_total > 0:
        log.debug(f"  grid consistency: {n_grid_rows_y} row-Y + {n_grid_cols_x} col-X soft constraints (weight {GRID_W:.2f})")

    def _add_grid_consistency(A_, b_, row_, w):
        """Append row-Y and col-X consistency constraints to the lstsq.
        Returns the new row index. Operates in-place on A_, b_."""
        for tiles in tiles_by_row.values():
            for k in range(len(tiles) - 1):
                i, j = tiles[k], tiles[k + 1]
                A_[row_, 3 * i + 1] = w
                A_[row_, 3 * j + 1] = -w
                row_ += 1
        for tiles in tiles_by_col.values():
            for k in range(len(tiles) - 1):
                i, j = tiles[k], tiles[k + 1]
                A_[row_, 3 * i] = w
                A_[row_, 3 * j] = -w
                row_ += 1
        return row_

    # Variables packed as [tx_0, ty_0, s_0, tx_1, ty_1, s_1, ...].
    # Per-pair translation: full weight on the dominant axis (|dx| vs
    # |dy|), ``cross_axis_weight`` × full on the cross axis.
    # Default 1.0 (= equal weight on both axes) preserves feature
    # continuity across column/row seams (verified: CMB chalk lines
    # span columns; reducing V-pair Y weight broke them).
    # Reduce toward 0 for data with strong per-column / per-row
    # stage Y/X drift (e.g. BPN305.02B's 29-px spread of inter-row
    # dy across columns), to let the dominant-axis constraint win.
    # Patch constraints (full XY information per pair) carry on
    # regardless.
    n_patches_total = sum(len(p) for _, _, p in patch_records)
    n_rows = (
        2 * len(pair_offsets)            # per-pair translation
        + 2 * n_patches_total            # per-patch (x and y)
        + 3 * n                          # reg on (tx, ty, s)
        + 3                              # pin tile 0 (tx, ty, s)
        + n_grid_total                   # row-Y + col-X consistency
    )
    A = np.zeros((n_rows, 3 * n), dtype=np.float64)
    b_vec = np.zeros(n_rows, dtype=np.float64)
    row = 0
    # M2: ambiguity factor from CC-peak top1/top2 ratio. Pairs whose CC
    # surface had two near-equal peaks (ratio ≈ 1) are off-by-cell-period
    # candidates; downweight their contribution to the global solve so
    # neighbour pairs with cleaner peaks dominate the column/row layout.
    # Pairs without a recorded ratio (phase-corr skipped or failed) get
    # neutral weight 1.0 -- preserves existing behaviour.
    def _amb_factor(ia: int, ib: int) -> float:
        pr = pair_peak_ratio.get((ia, ib))
        if pr is None:
            return 1.0
        return float(min(1.0, max(0.1, pr - 1.0)))
    for ia, ib, dx, dy, _ in pair_offsets:
        wp = float(min(tile_sharp_w[ia], tile_sharp_w[ib])) * _amb_factor(ia, ib)
        if abs(dx) >= abs(dy):  # V-pair: column-to-column, X is dominant
            wp_x, wp_y = wp, wp * cross_axis_weight
        else:                   # H-pair: row-to-row, Y is dominant
            wp_x, wp_y = wp * cross_axis_weight, wp
        A[row, 3 * ia] = -wp_x; A[row, 3 * ib] = wp_x
        b_vec[row] = wp_x * dx; row += 1
        A[row, 3 * ia + 1] = -wp_y; A[row, 3 * ib + 1] = wp_y
        b_vec[row] = wp_y * dy; row += 1
    for ia, ib, patches in patch_records:
        wp = float(min(tile_sharp_w[ia], tile_sharp_w[ib]))
        for (xa, ya, xb, yb, _ncc) in patches:
            A[row, 3 * ia] = wp
            A[row, 3 * ib] = -wp
            A[row, 3 * ia + 2] = wp * xa
            A[row, 3 * ib + 2] = -wp * xb
            b_vec[row] = 0.0
            row += 1
            A[row, 3 * ia + 1] = wp
            A[row, 3 * ib + 1] = -wp
            A[row, 3 * ia + 2] = wp * ya
            A[row, 3 * ib + 2] = -wp * yb
            b_vec[row] = 0.0
            row += 1
    for i in range(n):
        A[row, 3 * i] = REG_W; b_vec[row] = REG_W * init_pos[i, 0]; row += 1
        A[row, 3 * i + 1] = REG_W; b_vec[row] = REG_W * init_pos[i, 1]; row += 1
        A[row, 3 * i + 2] = REG_S; b_vec[row] = REG_S * 1.0; row += 1
    A[row, 0] = PIN_W; b_vec[row] = PIN_W * init_pos[0, 0]; row += 1
    A[row, 1] = PIN_W; b_vec[row] = PIN_W * init_pos[0, 1]; row += 1
    A[row, 2] = PIN_W; b_vec[row] = PIN_W * 1.0; row += 1
    if GRID_W > 0:
        row = _add_grid_consistency(A, b_vec, row, GRID_W)
    sol, *_ = np.linalg.lstsq(A, b_vec, rcond=None)
    sol3 = sol.reshape(n, 3)
    positions = sol3[:, :2]
    scales = sol3[:, 2]

    # Iterative residual-based outlier rejection. After the initial
    # solve, pairs whose detected offset disagrees with the GLOBAL
    # SOLUTION (not the raw median) are likely the bad matches that
    # other neighbours' constraints "outvoted". Drop them and re-solve.
    # Different from MAD pre-filtering: MAD on raw offsets kills
    # legitimate per-tile drift; residual rejection only kills pairs
    # whose detected offset disagrees with what their tiles' OTHER
    # neighbours unanimously want.
    def _solve(pair_offsets_local, patch_records_local):
        n_p = sum(len(p) for _, _, p in patch_records_local)
        rows = 2 * len(pair_offsets_local) + 2 * n_p + 3 * n + 3 + n_grid_total
        A_l = np.zeros((rows, 3 * n), dtype=np.float64)
        b_l = np.zeros(rows, dtype=np.float64)
        r = 0
        for ia, ib, dx, dy, _ in pair_offsets_local:
            wp = float(min(tile_sharp_w[ia], tile_sharp_w[ib])) * _amb_factor(ia, ib)
            if abs(dx) >= abs(dy):  # V-pair: X dominant
                wp_x, wp_y = wp, wp * cross_axis_weight
            else:                   # H-pair: Y dominant
                wp_x, wp_y = wp * cross_axis_weight, wp
            A_l[r, 3 * ia] = -wp_x; A_l[r, 3 * ib] = wp_x
            b_l[r] = wp_x * dx; r += 1
            A_l[r, 3 * ia + 1] = -wp_y; A_l[r, 3 * ib + 1] = wp_y
            b_l[r] = wp_y * dy; r += 1
        for ia, ib, patches in patch_records_local:
            wp = float(min(tile_sharp_w[ia], tile_sharp_w[ib]))
            for (xa, ya, xb, yb, _ncc) in patches:
                A_l[r, 3 * ia] = wp
                A_l[r, 3 * ib] = -wp
                A_l[r, 3 * ia + 2] = wp * xa
                A_l[r, 3 * ib + 2] = -wp * xb
                r += 1
                A_l[r, 3 * ia + 1] = wp
                A_l[r, 3 * ib + 1] = -wp
                A_l[r, 3 * ia + 2] = wp * ya
                A_l[r, 3 * ib + 2] = -wp * yb
                r += 1
        for i in range(n):
            A_l[r, 3 * i] = REG_W; b_l[r] = REG_W * init_pos[i, 0]; r += 1
            A_l[r, 3 * i + 1] = REG_W; b_l[r] = REG_W * init_pos[i, 1]; r += 1
            A_l[r, 3 * i + 2] = REG_S; b_l[r] = REG_S * 1.0; r += 1
        A_l[r, 0] = PIN_W; b_l[r] = PIN_W * init_pos[0, 0]; r += 1
        A_l[r, 1] = PIN_W; b_l[r] = PIN_W * init_pos[0, 1]; r += 1
        A_l[r, 2] = PIN_W; b_l[r] = PIN_W * 1.0; r += 1
        if GRID_W > 0:
            r = _add_grid_consistency(A_l, b_l, r, GRID_W)
        sol_l, *_ = np.linalg.lstsq(A_l, b_l, rcond=None)
        s3 = sol_l.reshape(n, 3)
        return s3[:, :2], s3[:, 2]

    # Pair-offset residuals only -- DON'T drop individual patches. On the
    # first iteration the scale parameters haven't been allowed to fit yet
    # (REG_S pulls them toward 1.0), so edge-of-overlap patches show large
    # canvas residuals proportional to (scale-1) × half-tile-width (~60 px
    # for 1% scale on 6000-px tiles). Those are the patches carrying the
    # scale signal; dropping them collapses scale back to 1.0 and we lose
    # the very correction we're trying to apply.
    name_by_idx = {i: name for name, i in name_to_idx.items()}
    for _it in range(4):
        residuals = []
        for k, (ia, ib, dx, dy, _q) in enumerate(pair_offsets):
            actual_dx = positions[ib, 0] - positions[ia, 0]
            actual_dy = positions[ib, 1] - positions[ia, 1]
            err = float(np.hypot(actual_dx - dx, actual_dy - dy))
            residuals.append(err)
        med_res = float(np.median(residuals)) if residuals else 0.0
        # Two-stage residual filter:
        #
        # Stage 1: gross outliers (residual > 3 × median, capped 60-200 px
        #   adaptively) — these are usually catastrophic ORB failures
        #   that need to go regardless of pattern.
        # Stage 2: among the survivors, drop pairs whose residual is
        #   APPROXIMATELY AN INTEGER CELL_PERIOD MULTIPLE — the
        #   off-by-cell-period signature.
        #
        # Why two stages: the prior single-stage rule "drop if residual
        # > threshold" had a cascade-failure mode. After iter 1 dropped
        # legitimate outliers, the lstsq re-solve shifted positions so
        # that previously-OK measurements suddenly had high residuals;
        # iter 2 then dropped those legitimate measurements, collapsing
        # the connectivity graph. By keeping all "lstsq compromise"
        # residuals (those NOT at a cell-period multiple) we let the
        # solve absorb the disagreement instead of amputating the pair.
        # Verified case: CMB 213.01 col_0005_row_0005→col_0006_row_0005
        # had residual 232 px in iter 2 (= 1.23 × cell_period — NOT a
        # multiple, so a real measurement that lstsq placed wrong by
        # 232 px due to other constraints). Old rule dropped it; new
        # rule keeps it, and the cascade is broken.
        cap = 60.0 if med_res <= 30.0 else 200.0
        threshold = max(15.0, min(cap, 3.0 * med_res))
        # Conservative drop policy. Three regimes:
        #
        #   A. r ≤ threshold: keep (typical case, pair is fine).
        #   B. r > threshold AND cell_period known AND r ≈ N×cell_period:
        #      drop (off-by-cell-period signature, classic ORB failure
        #      mode that won't self-correct on next iteration).
        #   C. r > threshold otherwise: keep with caution. The lstsq
        #      may have compromised this pair due to other constraints;
        #      dropping causes the cascade failure documented in
        #      improvement 1's preamble. Let a future iteration's
        #      tighter median catch it if it's genuinely bad, but
        #      don't amputate connectivity preemptively.
        #
        # Cell_period unknown: fall back to threshold-only (legacy
        # behaviour for specimens where the FFT couldn't detect a
        # period in 10–200 px).
        if cell_period_hint is not None:
            CELL_TOL_RES = 0.15
            cph = float(cell_period_hint)
            def _is_cell_multiple_res(r: float) -> bool:
                if r < 0.7 * cph:
                    return False
                n = r / cph
                nearest = round(n)
                return nearest >= 1 and abs(n - nearest) < CELL_TOL_RES
            keep = []
            for i, r in enumerate(residuals):
                if r <= threshold:
                    keep.append(i)
                    continue
                if _is_cell_multiple_res(r):
                    continue  # off-by-cell-period: drop
                keep.append(i)  # gross residual but not cell-period: lstsq compromise, keep
        else:
            keep = [i for i, r in enumerate(residuals) if r <= threshold]
        if len(keep) == len(pair_offsets):
            break
        if len(keep) < 4:
            break
        # Log which pairs got dropped so we can spot bad-detection patterns.
        dropped_descs = []
        for i, r in enumerate(residuals):
            if r > threshold:
                ia, ib, dx, dy, _q = pair_offsets[i]
                dropped_descs.append(f"{name_by_idx[ia][:14]}→{name_by_idx[ib][:14]} (res={r:.0f}px)")
        new_pairs = [pair_offsets[i] for i in keep]
        dropped_keys = {(p[0], p[1]) for p in pair_offsets} - {(p[0], p[1]) for p in new_pairs}
        new_patches = [pr for pr in patch_records if (pr[0], pr[1]) not in dropped_keys]
        log.debug(f"  per-pair refine iter {_it+1}: dropped {len(pair_offsets) - len(new_pairs)} pairs "
            f"(residual > {threshold:.0f}px, median {med_res:.1f}): {', '.join(dropped_descs[:3])}"
            + (f" +{len(dropped_descs)-3} more" if len(dropped_descs) > 3 else ""))
        pair_offsets = new_pairs
        patch_records = new_patches
        positions, scales = _solve(pair_offsets, patch_records)

    # Final per-pair refinement, no grid prior.
    # Each surviving pair gets one more pass of FFT phase-correlation on
    # its overlap rectangle, seeded from the lstsq positions. The refined
    # offset feeds a minimal lstsq with only per-pair translation rows + a
    # 2-D pin + tiny per-tile L2 toward the prior positions for numerical
    # regularization (graphs with ~N pair edges over N tiles can be
    # rank-deficient -- the small anchor breaks the underdetermined
    # symmetry without biasing the result toward the auto-grid). No grid
    # consistency, no scale rows. Replaces the prior lstsq's compromise
    # between per-pair detections and grid priors with what the
    # cross-correlation peak says on the SOLVED canvas, which is the
    # exact metric seam_qa reports. Off by default; --final-refine to
    # enable.
    if final_refine and pair_offsets:
        # Bound how far the post-lstsq FFT snap can move a pair from its
        # lstsq-solved position. 30 px (the old default) assumed the
        # lstsq was already within sub-pixel of truth -- true on
        # well-constrained specimens but false on sparse-content data
        # like CMB 213.01, where the prior-dominated solve can be 100+
        # px off and a 30-px cap traps tiles in the wrong position.
        # Adaptive bound: 0.6 × cell_period when known (caps the snap
        # below one cell-period so the FFT can't lock onto an alternate
        # cell-aligned peak), else a generous absolute fallback.
        if cell_period_hint is not None:
            FR_MAX_RES_FULL = max(30.0, 0.6 * float(cell_period_hint))
        else:
            FR_MAX_RES_FULL = 60.0
        # Confidence gate: peak/noise ratio in [0, 1]. Pairs whose
        # overlap region is asymmetric (e.g. wood disc edge meeting
        # background) have FFT peaks that are weak / noise-dominated;
        # snapping to those moves the tile based on whichever scrap of
        # content happens to dominate, which can REGRESS alignment that
        # the lstsq already had right. Below FR_MIN_CONF we keep the
        # lstsq position unchanged.
        FR_MIN_CONF = 0.3
        n_corrected = 0
        n_skipped_low_conf = 0
        n_total_pairs = len(pair_offsets)
        refined_pair_offsets = []
        corr_mags: list[float] = []
        for (ia_, ib_, dx_old, dy_old, q_old) in pair_offsets:
            cur_dx = float(positions[ib_, 0] - positions[ia_, 0])
            cur_dy = float(positions[ib_, 1] - positions[ia_, 1])
            a_full = _cache_get(name_path[ia_][0])
            b_full = _cache_get(name_path[ib_][0])
            if a_full is None or b_full is None:
                refined_pair_offsets.append((ia_, ib_, cur_dx, cur_dy, q_old))
                continue
            c = _seam_qa_overlap_shift(
                a_full, b_full, cur_dx, cur_dy,
                max_residual_full=FR_MAX_RES_FULL,
            )
            if c is None:
                refined_pair_offsets.append((ia_, ib_, cur_dx, cur_dy, q_old))
                continue
            sub_dx, sub_dy, peak_conf = c
            if peak_conf < FR_MIN_CONF:
                # Low-confidence FFT peak: keep lstsq position untouched.
                refined_pair_offsets.append((ia_, ib_, cur_dx, cur_dy, q_old))
                n_skipped_low_conf += 1
                continue
            refined_pair_offsets.append(
                (ia_, ib_, cur_dx + sub_dx, cur_dy + sub_dy, q_old)
            )
            corr_mags.append(float(np.hypot(sub_dx, sub_dy)))
            n_corrected += 1
        if corr_mags:
            corr_med = float(np.median(corr_mags))
            corr_max = float(np.max(corr_mags))
        else:
            corr_med = corr_max = 0.0
        log(
            f"      final-refine: {n_corrected}/{n_total_pairs} pairs corrected "
            f"(median |Δ|={corr_med:.1f}px, max |Δ|={corr_max:.1f}px)"
        )
        # Minimal solve: per-pair translation rows + 2-D pin on tile 0 +
        # tiny per-tile L2 anchor (positions only, 2*n vars). The L2
        # weight is FR_REG_W = 5% of init_anchor: enough to keep the LSQ
        # well-conditioned on graphs that drop below the spanning-tree
        # threshold after residual rejection, but ~20× weaker than the
        # main solve's anchor so the per-pair phase-corr signal still
        # dominates on connected sub-graphs.
        FR_REG_W = max(1e-3, 0.05 * float(init_anchor))
        n_rows_fr = 2 * len(refined_pair_offsets) + 2 + 2 * n
        A_fr = np.zeros((n_rows_fr, 2 * n), dtype=np.float64)
        b_fr = np.zeros(n_rows_fr, dtype=np.float64)
        rfr = 0
        for ia_fr, ib_fr, dx_fr, dy_fr, _q_fr in refined_pair_offsets:
            wp = float(min(tile_sharp_w[ia_fr], tile_sharp_w[ib_fr]))
            A_fr[rfr, 2 * ia_fr] = -wp; A_fr[rfr, 2 * ib_fr] = wp
            b_fr[rfr] = wp * dx_fr; rfr += 1
            A_fr[rfr, 2 * ia_fr + 1] = -wp; A_fr[rfr, 2 * ib_fr + 1] = wp
            b_fr[rfr] = wp * dy_fr; rfr += 1
        A_fr[rfr, 0] = PIN_W; b_fr[rfr] = PIN_W * init_pos[0, 0]; rfr += 1
        A_fr[rfr, 1] = PIN_W; b_fr[rfr] = PIN_W * init_pos[0, 1]; rfr += 1
        # Anchor each tile to its CURRENT (lstsq-solved) position, not to
        # the auto-grid init. The phase-corr correction is small (≤30 px)
        # so the prior-solve positions are the right reference: the
        # anchor stops disconnected sub-graphs from drifting, while the
        # per-pair rows still nudge toward the corrected relative offsets.
        for i in range(n):
            A_fr[rfr, 2 * i] = FR_REG_W; b_fr[rfr] = FR_REG_W * float(positions[i, 0]); rfr += 1
            A_fr[rfr, 2 * i + 1] = FR_REG_W; b_fr[rfr] = FR_REG_W * float(positions[i, 1]); rfr += 1
        sol_fr, *_ = np.linalg.lstsq(A_fr, b_fr, rcond=None)
        positions = sol_fr.reshape(n, 2)
        pair_offsets = refined_pair_offsets

    coords_refined: dict[str, tuple[float, float]] = {}
    tile_scales: dict[str, float] = {}
    max_dx_adj = 0.0; max_dy_adj = 0.0
    for fname, init_xy in coords_init.items():
        if fname in name_to_idx:
            i = name_to_idx[fname]
            coords_refined[fname] = (float(positions[i, 0]), float(positions[i, 1]))
            tile_scales[fname] = float(scales[i])
            max_dx_adj = max(max_dx_adj, abs(positions[i, 0] - init_xy[0]))
            max_dy_adj = max(max_dy_adj, abs(positions[i, 1] - init_xy[1]))
        else:
            coords_refined[fname] = init_xy
            tile_scales[fname] = 1.0
    mean_q = float(np.mean([p[4] for p in pair_offsets]))
    s_min = float(min(tile_scales.values()))
    s_max = float(max(tile_scales.values()))

    # Safety: reject if any tile moved >half-tile, or if any per-tile scale
    # differs from 1 by more than 5% (anything above that is the lstsq
    # diverging on bad patch matches, not real lens distortion).
    sanity_limit_x = 0.5 * full_w
    sanity_limit_y = 0.5 * full_h
    if max_dx_adj > sanity_limit_x or max_dy_adj > sanity_limit_y:
        log(
            f"  per-pair refine: REJECTED (max adj x={max_dx_adj:.0f}px "
            f"y={max_dy_adj:.0f}px exceeds half-tile sanity limit). "
            f"Falling back to initial coords. "
            f"Pass --no-refine to silence this attempt."
        )
        return coords_init, {}, []
    # Per-tile scale clamp. Real lens curvature / focal-plane drift between
    # tiles is well under ±2%; anything larger is the lstsq diverging on a
    # bad patch match. Clamp each tile individually rather than rejecting
    # the whole solve -- one wild tile shouldn't kill the well-fit ones.
    n_clamped = 0
    for k_, v in list(tile_scales.items()):
        if v < 0.98:
            tile_scales[k_] = 0.98; n_clamped += 1
        elif v > 1.02:
            tile_scales[k_] = 1.02; n_clamped += 1
    if n_clamped > 0:
        log.debug(f"  per-pair refine: clamped {n_clamped} tiles' scales to ±2% (raw range [{s_min:.4f}, {s_max:.4f}])")
    s_min = float(min(tile_scales.values()))
    s_max = float(max(tile_scales.values()))
    log(
        f"      {len(pair_offsets)} pairs aligned (mean confidence {mean_q:.2f}), "
        f"max drift {max_dx_adj:.0f}×{max_dy_adj:.0f} px"
    )
    log.debug(
        f"  per-pair refine detail: scale range [{s_min:.4f}, {s_max:.4f}] "
        f"({n_patches_total} patches), "
        f"sharpness weights [{float(tile_sharp_w.min()):.2f}, {float(tile_sharp_w.max()):.2f}]"
    )
    # Surface per-pair detected offsets so the QA tool can compare its
    # measured misalignment against what the registration thought it
    # produced (revealing where the global lstsq compromised). M1: also
    # surface per-method offsets (orb / pc / edge_pc) and the CC-peak
    # ratio so seam_qa can pinpoint *which* method drifted on a flagged
    # pair, instead of only seeing the consensus result.
    pair_records = []
    for (ia, ib, dx, dy, q) in pair_offsets:
        meth = pair_method_records.get((ia, ib), {})
        pair_records.append({
            "a": name_path[ia][0],
            "b": name_path[ib][0],
            "dx": float(dx),
            "dy": float(dy),
            "q": float(q),
            "orb_dx": meth.get("orb_dx"),
            "orb_dy": meth.get("orb_dy"),
            "pc_dx": meth.get("pc_dx"),
            "pc_dy": meth.get("pc_dy"),
            "edge_dx": meth.get("edge_dx"),
            "edge_dy": meth.get("edge_dy"),
            "macro_dx": meth.get("macro_dx"),
            "macro_dy": meth.get("macro_dy"),
            "macro_conf": meth.get("macro_conf"),
            "pc_peak_ratio": meth.get("pc_peak_ratio"),
        })
    return coords_refined, tile_scales, pair_records



def _ram_peak_mb() -> float:
    """Peak resident-set size for the current process. Linux returns ru_maxrss
    in KB; macOS returns it in bytes -- handle both so the watermark line
    is comparable across machines."""
    import resource as _r
    import sys as _s
    rss = _r.getrusage(_r.RUSAGE_SELF).ru_maxrss
    return rss / 1e6 if _s.platform == "darwin" else rss / 1024.0


def stitch_folder(folder: Path, out_dir: Path, *, nominal: bool, mode: str, feather_power: float, flat_field: bool, tile_match: bool, seam_sigma: float, feather_band: int, cross_axis_weight: float, init_anchor: float, grid_consistency: float, ncc_min: float, auto_grid: bool, overlap_x: int | None, overlap_y: int | None, refine: bool, final_refine: bool, gain_clamp: tuple[float, float], fast: bool, test: bool, override_previous: bool, tag: str, log):
    log(f"\n[{folder.name}]" + (f" [tag: {tag}]" if tag else ""))
    suffix = ".test" if test else ""
    # Tag inserted between the folder name and the type suffix so that
    # parameter-variant runs (e.g. --grid-consistency 0.1 vs 0.5) can
    # coexist in the same out-dir without overwriting. seam_qa picks
    # the tag up automatically -- its suffix-stripping treats the tag
    # as part of the file's base name, and the matching _coords json
    # has the same tag, so QA finds it without code changes.
    tag_part = f"_{tag}" if tag else ""
    full_path = out_dir / f"{folder.name}{tag_part}_full{suffix}.tif"
    prev_path = out_dir / f"{folder.name}{tag_part}_preview{suffix}.jpg"
    # Skip if a prior run's outputs are already on disk; --override-previous
    # forces a re-run. Both files must be present and non-empty -- a stray
    # zero-byte file from an interrupted prior run shouldn't count as done.
    if (
        not override_previous
        and full_path.exists() and full_path.stat().st_size > 0
        and prev_path.exists() and prev_path.stat().st_size > 0
    ):
        log(f"  outputs already in {out_dir} (use --override-previous to re-run); skipping")
        return True

    timings: dict[str, float] = {}
    ram: dict[str, float] = {}
    TOTAL_STEPS = 5

    # (1/5) detecting tile layout
    log.step(1, TOTAL_STEPS, "detecting tile layout...")
    t = time.perf_counter()
    coords: dict | None = None
    src: str | None = None
    if not auto_grid:
        coords, src = load_coords(folder, prefer_nominal=nominal)
    if coords is None:
        coords, src = auto_grid_coords(
            folder, log,
            manual_overlap_x=overlap_x, manual_overlap_y=overlap_y,
        )
    timings["coords"] = time.perf_counter() - t
    if coords is None:
        log("      no TileConfiguration.* and no col_*_row_*.jpg files -- skipping")
        return False
    log(f"      {len(coords)} tiles via {src}")

    # (2/5) refining alignment
    src_lc = (src or "").lower()
    is_fiji_registered = "registered" in src_lc
    refine_now = refine and not is_fiji_registered
    tile_scales: dict[str, float] = {}
    pair_records: list = []
    if refine_now:
        log.step(2, TOTAL_STEPS, "refining alignment...")
        t = time.perf_counter()
        coords, tile_scales, pair_records = refine_per_tile_positions(folder, coords, log, ncc_min=ncc_min, cross_axis_weight=cross_axis_weight, fast=fast, init_anchor=init_anchor, grid_consistency=grid_consistency, final_refine=final_refine)
        timings["refine"] = time.perf_counter() - t
        ram["after_refine_mb"] = _ram_peak_mb()
    elif refine and is_fiji_registered:
        log.step(2, TOTAL_STEPS, "alignment: using Fiji's per-tile registration (skipping refine)")
    else:
        log.step(2, TOTAL_STEPS, "alignment: refine disabled")

    # (3/5) matching tile colors
    ds = TEST_DOWNSAMPLE if test else 1
    if flat_field or tile_match:
        log.step(3, TOTAL_STEPS, "matching tile colors...")
    else:
        log.step(3, TOTAL_STEPS, "color matching: skipped")
    if flat_field:
        t = time.perf_counter()
        correction = estimate_flat_field(folder, coords, ds, log)
        timings["flat_field"] = time.perf_counter() - t
    else:
        correction = None
    if tile_match:
        t = time.perf_counter()
        gains = estimate_tile_gains(folder, coords, log, gain_clamp=gain_clamp)
        timings["tile_gains"] = time.perf_counter() - t
    else:
        gains = None

    # (4/5) building canvas
    log.step(4, TOTAL_STEPS, "building canvas...")
    t = time.perf_counter()
    if mode == "winner":
        canvas = _build_canvas_winner(
            folder, coords, downsample=ds, seam_sigma=seam_sigma,
            flat_field=correction, tile_gains=gains, tile_scales=tile_scales,
            feather_band=feather_band, log=log,
        )
    elif mode == "feather":
        canvas = build_canvas(
            folder, coords, downsample=ds,
            blend=True, feather_power=feather_power,
            flat_field=correction, tile_gains=gains, tile_scales=tile_scales, log=log,
        )
    elif mode == "hard":
        canvas = build_canvas(
            folder, coords, downsample=ds,
            blend=False, feather_power=1.0, tile_scales=tile_scales, log=log,
        )
    else:
        raise ValueError(f"unknown mode: {mode}")
    timings["canvas"] = time.perf_counter() - t
    ram["after_canvas_mb"] = _ram_peak_mb()

    # Sidecar JSON of per-tile coords + scales — consumed by seam_qa.py
    # so QA can locate seam lines without re-running the registration.
    import json
    coords_path = out_dir / f"{folder.name}{tag_part}_coords{suffix}.json"
    # Compute the canvas-anchor offset that build_canvas applies (it shifts
    # so the leftmost/topmost tile lands at (0, 0)). QA needs the coords
    # in the same frame as the rendered canvas.
    if coords:
        anchor_x = min(x for x, _ in coords.values())
        anchor_y = min(y for _, y in coords.values())
    else:
        anchor_x = anchor_y = 0.0
    with Image.open(folder / next(iter(coords))) as _im:
        tile_w0, tile_h0 = _im.size
    coords_payload = {
        "folder": folder.name,
        "tile_size": [tile_w0, tile_h0],
        "downsample": ds,
        "anchor": [float(anchor_x), float(anchor_y)],
        "tiles": {
            fname: {
                "x": float(x - anchor_x),
                "y": float(y - anchor_y),
                "scale": float(tile_scales.get(fname, 1.0)),
            }
            for fname, (x, y) in coords.items()
        },
        # Per-pair detected offsets (the algorithm's claim, before the
        # global lstsq compromised). seam_qa uses these to flag pairs
        # where measured-vs-claimed misalignment differs significantly
        # (= the global solve diluted a good measurement).
        "pairs": pair_records,
    }
    coords_path.write_text(json.dumps(coords_payload, indent=2))

    # (5/5) saving outputs
    log.step(5, TOTAL_STEPS, "saving outputs...")
    t = time.perf_counter()
    save_full(canvas, full_path, log=log)
    timings["save_full"] = time.perf_counter() - t
    t = time.perf_counter()
    save_preview(canvas, prev_path, target=PREVIEW_TARGET_BYTES, log=log)
    timings["save_preview"] = time.perf_counter() - t
    ram["after_save_mb"] = _ram_peak_mb()

    total_s = sum(timings.values())
    peak_mb = max(ram.values()) if ram else 0.0
    log(f"  done in {total_s:.1f}s, peak RAM {peak_mb / 1024:.1f} GB")
    # Full timing/ram breakdown still saved to _log.txt for QA.
    log.debug("  timing: " + "  ".join(f"{k}={v:.1f}s" for k, v in timings.items())
              + f"  total={total_s:.1f}s")
    if ram:
        log.debug("  ram peak (MB): " + "  ".join(f"{k}={v:.0f}" for k, v in ram.items()))

    ok_full = verify(full_path, log)
    ok_prev = verify(prev_path, log)
    if not (ok_full and ok_prev):
        return False
    return True


def discover_folders(root: Path):
    return sorted(
        p for p in root.iterdir()
        if p.is_dir() and not p.name.startswith(("_", "."))
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folders", nargs="*", help="Folders to stitch. May be bare folder names (resolved against --data-root) or full paths. Default: all subfolders of --data-root.")
    ap.add_argument("--data-root", default="data", help="Root directory holding specimen folders (default: ./data)")
    ap.add_argument("--out", default="_stitched", help="Output directory (default: ./_stitched)")
    ap.add_argument(
        "--test", action="store_true",
        help=f"Downsample tiles {TEST_DOWNSAMPLE}x in memory for fast verification",
    )
    ap.add_argument(
        "--nominal", action="store_true",
        help="Force the uniform TileConfiguration.txt grid (default uses "
             "TileConfiguration.registered.txt when present, since the "
             "nominal step is in stage units, not pixels)",
    )
    ap.add_argument(
        "--mode", choices=["winner", "feather", "hard"], default="winner",
        help="Compositing mode. winner (default): each pixel comes from the "
             "single tile whose centre is closest -- no averaging, max sharpness. "
             "feather: weighted average across overlaps (set --feather-power). "
             "hard: last-painted-wins, exposes raw seams (diagnostic).",
    )
    ap.add_argument(
        "--feather-power", type=float, default=16.0,
        help="Used only by --mode feather. Higher = sharper tile centres + "
             "thinner blend band. Default 16.",
    )
    ap.add_argument(
        "--flat-field", dest="flat_field", action="store_true",
        help="Enable radial-fit vignette correction (off by default). Useful "
             "if you see darker rings at tile boundaries; the radial fit is "
             "tile-uniform and cannot create vertical/horizontal bands.",
    )
    ap.add_argument(
        "--no-tile-match", dest="tile_match", action="store_false",
        help="Disable per-tile RGB gain matching. Default ON: each tile is "
             "scaled so its dominant colour matches the global median, "
             "removing the vertical bands caused by per-tile auto-exposure / "
             "white-balance drift.",
    )
    ap.add_argument(
        "--seam-sigma", type=float, default=0.0,
        help="Gaussian sigma applied only at Voronoi-boundary pixels in "
             "--mode winner (default 0, disabled). Set to e.g. 1.5 to "
             "soften visible seams at the cost of slight blur.",
    )
    ap.add_argument(
        "--tag", default="",
        help="Optional run tag inserted into output filenames between the "
             "folder name and the type suffix (e.g. --tag grid05 produces "
             "<folder>_grid05_full.tif). Lets parameter-variant runs "
             "(--grid-consistency 0.1 vs 0.5, --init-anchor 0.02 vs 0.05, "
             "etc.) coexist in the same --out dir without overwriting. "
             "seam_qa picks up the tag automatically from the input "
             "filename. Default: empty (no tag, original filenames).",
    )
    ap.add_argument(
        "--ncc-min", type=float, default=0.30,
        help="Minimum per-pair quality score (ORB inlier-fraction OR NCC peak "
             "OR macro confidence) for a pair to be admitted to the global "
             "lstsq. Default 0.30. Lower (e.g. 0.20) admits weaker pairs -- "
             "useful on sparse-content data where most pairs fail (CMB "
             "213.01 only had 9 pairs cleared out of ~100). Higher (e.g. "
             "0.40) rejects more borderline pairs but may leave parts of "
             "the canvas under-constrained.",
    )
    ap.add_argument(
        "--grid-consistency", type=float, default=0.1,
        help="Soft constraint that tiles in the same grid row share y0 and "
             "tiles in the same grid column share x0 (filename-derived "
             "col_NNNN_row_MMMM). Higher = stricter row/col alignment "
             "(less per-tile cross-axis drift). Default 0.1. Set 0 to "
             "disable (tiles fully independent, old behaviour). Bump to "
             "0.5+ on very rigid stages where cross-axis drift is "
             "suspected to be all noise; lower if real per-tile y / x "
             "drift within a row/col is expected.",
    )
    ap.add_argument(
        "--init-anchor", type=float, default=0.02,
        help="L2 weight of the regularizer that pulls each tile's solved "
             "position toward its auto-grid init coord. Higher = tighter "
             "anchor (less drift from the nominal stage step). Default 0.02 "
             "tolerates ~50 px per-tile drift with a soft pullback beyond "
             "that. Bump to 0.05-0.1 if you see large dy/dx drifts on "
             "well-behaved stages; lower to 0.005 for stages with real "
             "large per-tile drift you want the lstsq to follow.",
    )
    ap.add_argument(
        "--cross-axis-weight", type=float, default=1.0,
        help="Per-pair translation constraint weight on the cross axis "
             "(the axis perpendicular to the dominant displacement). "
             "Default 1.0 (= equal weight on both axes) preserves "
             "feature continuity across seams. Reduce toward 0 for "
             "data with strong per-column / per-row stage drift "
             "(e.g. ~0.3-0.5 if inter-row dy varies widely across "
             "columns), trading feature continuity for better "
             "individual-pair alignment.",
    )
    ap.add_argument(
        "--feather-band", type=int, default=16,
        help="Width in pixels of a pyramid-weighted feather band around "
             "seams in --mode winner. Default 16 — pyramid-weighted "
             "blend within ±16 px of every boundary heals hue jumps "
             "and lens-edge dimming while leaving tile interiors "
             "bit-exact. Set 0 for strict winner-take-all.",
    )
    ap.add_argument(
        "--no-auto-grid", dest="auto_grid", action="store_false",
        help="Use TileConfiguration*.txt (Fiji registered or nominal) "
             "instead of building the grid from filenames + NCC overlap "
             "detection. Default is auto-grid since the per-pair refine "
             "now matches Fiji's quality on most data.",
    )
    ap.set_defaults(auto_grid=True)
    ap.add_argument(
        "--overlap-x", type=int, default=None,
        help="Manual horizontal overlap in *full-resolution* pixels (auto-grid "
             "only). Bypasses NCC detection.",
    )
    ap.add_argument(
        "--overlap-y", type=int, default=None,
        help="Manual vertical overlap in full-resolution pixels (auto-grid only).",
    )
    ap.add_argument(
        "--no-refine", dest="refine", action="store_false",
        help="Disable per-pair NCC position refinement (default ON). The "
             "refinement recovers per-tile stage drift the uniform / nominal "
             "grid cannot model -- equivalent to Fiji's "
             "TileConfiguration.registered.txt. Disable for diagnostic "
             "comparison or when Fiji's registered file is already trusted.",
    )
    ap.add_argument(
        "--final-refine", dest="final_refine", action="store_true",
        help="EXPERIMENTAL. After the main lstsq solves global tile "
             "positions, run one more pass: re-measure each surviving "
             "pair's offset via FFT phase-correlation on the overlap "
             "rectangle (mirroring seam_qa's measurement), seeded from "
             "the lstsq positions, then re-solve with no grid prior. "
             "On wood-cell texture the cross-correlation peak is "
             "noise-limited at ~20 px (verified on CNB 213.03 A: "
             "applying the corrections regressed mean misalignment "
             "from 16 to 28 px because consecutive measurements on "
             "different canvases disagree). Useful as a diagnostic, "
             "off by default. May help on data where seam_qa residuals "
             "are >> the noise floor.",
    )
    ap.add_argument(
        "--gain-clamp", type=float, nargs=2, metavar=("LOW", "HIGH"),
        default=(0.85, 1.18),
        help="Per-channel tile-gain clamp (post-solve). Default (0.85, 1.18). "
             "Empirically every specimen's solver hits both bounds, BUT "
             "widening regresses tile-interior hue at seams (the LSQ pin "
             "on tile 0 gain=1.0 grows a systemic disparity with clamp "
             "width). Override only when experimenting -- e.g. on data "
             "with documented per-tile auto-WB drift exceeding the default "
             "bounds.",
    )
    ap.add_argument(
        "--override-previous", dest="override_previous", action="store_true",
        help="Re-run folders even if their _full and _preview outputs are "
             "already in --out. Default: skip such folders so a partial "
             "batch can resume without redoing completed work.",
    )
    ap.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show full per-stage diagnostics (overlap detection, "
             "ORB/PC divergences, per-pair timing breakdown, feather/seam "
             "pixel counts, etc). Default: hide these, show only the 5-step "
             "progress per folder. The complete log is always written to "
             "_log.txt regardless of this flag.",
    )
    ap.add_argument(
        "--fast", action="store_true",
        help="Trade per-pair sub-pixel precision for ~30-50%% wall-time. "
             "On pairs where ORB confidence >= 0.8 (typical wood-cell "
             "data), skips the standard + edge phase-correlation "
             "consensus passes. Also lowers ECC convergence "
             "(50 iter / eps 1e-4 instead of 200 / 1e-6). Pairs where "
             "ORB is uncertain still get the full treatment. Sub-pixel "
             "registration error grows from ~0.01 px to ~0.05 px -- "
             "rarely visible except at extreme seam zoom.",
    )
    args = ap.parse_args()

    data_root = Path(args.data_root)
    if args.folders:
        # Bare folder names (e.g. "CMN 202.01 A") are resolved against
        # data_root; absolute or already-relative-with-slash paths are
        # used as-is.
        folders = []
        for f in args.folders:
            p = Path(f)
            if p.exists():
                folders.append(p)
            elif (data_root / f).exists():
                folders.append(data_root / f)
            else:
                folders.append(p)  # let downstream produce a clear error
    elif data_root.exists():
        folders = discover_folders(data_root)
    else:
        folders = discover_folders(Path.cwd())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "_log.txt"
    log_lines: list[str] = []

    class _Log:
        """Two-tier logger: __call__ is info-level (always shown on
        stdout, always saved to _log.txt); .debug is verbose-only (saved
        always, printed only when --verbose). .step prints a "(n/total)
        message" header for the current sub-step. The file log keeps
        every line so seam_qa and post-mortem inspection have full
        detail regardless of terminal verbosity."""
        def __init__(self, verbose: bool):
            self.verbose = verbose

        def __call__(self, msg: str = "") -> None:
            print(msg, flush=True)
            log_lines.append(msg)

        def debug(self, msg: str = "") -> None:
            log_lines.append(msg)
            if self.verbose:
                print(msg, flush=True)

        def step(self, n: int, total: int, msg: str) -> None:
            line = f"  ({n}/{total}) {msg}"
            print(line, flush=True)
            log_lines.append(line)

    log = _Log(args.verbose)

    # Header lines go to file always; only printed under --verbose to keep
    # the default terminal output focused on the per-folder progress.
    log.debug(f"# stitch.py run @ {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    log.debug(
        f"# coords:     "
        f"{'auto-grid' if args.auto_grid else ('nominal' if args.nominal else 'registered (fallback nominal, then auto-grid)')}"
    )
    log.debug(f"# mode:       {args.mode}" + (f" (power={args.feather_power})" if args.mode == 'feather' else ""))
    log.debug(f"# flat field: {args.flat_field}")
    log.debug(f"# tile match: {args.tile_match}")
    log.debug(f"# refine:     {args.refine}" + (" (--fast)" if args.fast else ""))
    log.debug(f"# seam sigma: {args.seam_sigma}")
    log.debug(f"# overlap-x/y manual: {args.overlap_x} / {args.overlap_y}")
    log.debug(f"# test mode:  {args.test}")
    log.debug(f"# folders:    {[f.name for f in folders]}")
    log.debug(f"# override-previous: {args.override_previous}")

    n_total = len(folders)
    ok = 0
    interrupted = False
    try:
        for i, fld in enumerate(folders, start=1):
            log(f"\n[{i}/{n_total}] {fld.name}")
            try:
                if stitch_folder(
                    fld, out_dir,
                    nominal=args.nominal, mode=args.mode,
                    feather_power=args.feather_power, flat_field=args.flat_field,
                    tile_match=args.tile_match, seam_sigma=args.seam_sigma,
                    feather_band=args.feather_band,
                    cross_axis_weight=args.cross_axis_weight,
                    init_anchor=args.init_anchor,
                    grid_consistency=args.grid_consistency,
                    ncc_min=args.ncc_min,
                    tag=args.tag,
                    auto_grid=args.auto_grid,
                    overlap_x=args.overlap_x, overlap_y=args.overlap_y,
                    refine=args.refine,
                    final_refine=args.final_refine,
                    gain_clamp=tuple(args.gain_clamp),
                    fast=args.fast,
                    test=args.test,
                    override_previous=args.override_previous,
                    log=log,
                ):
                    ok += 1
            except KeyboardInterrupt:
                # Bubble up to the outer handler -- don't let the inner
                # `except Exception` swallow Ctrl+C.
                raise
            except Exception as e:
                log(f"[{fld.name}] ERROR: {e}")
    except KeyboardInterrupt:
        interrupted = True
        log(f"\n[interrupted] stopped by user; {ok}/{n_total} folders completed")

    status = "Interrupted" if interrupted else "Done"
    log(f"\n{status}: {ok}/{n_total} folders -> {out_dir.resolve()}")
    # Always persist the log (even on interrupt) so the user can inspect
    # what happened in the partial run.
    try:
        log_path.write_text("\n".join(log_lines), encoding="utf-8")
    except OSError as e:
        print(f"WARN: failed to write {log_path}: {e}", flush=True)
    if interrupted:
        # Standard convention: 130 = 128 + SIGINT(2). Lets shell scripts
        # distinguish a clean exit from a user-cancelled one.
        import sys as _sys
        _sys.exit(130)


if __name__ == "__main__":
    main()
