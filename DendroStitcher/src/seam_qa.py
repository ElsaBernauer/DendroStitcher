#!/usr/bin/env python3
"""
seam_qa.py — flag bad seams in a stitched image.

Reads a `<folder>_full.tif` (or `_preview.jpg`) plus its companion
`<folder>_coords.json` (written by stitch.py), and measures THREE
independent QA signals at every adjacent-tile seam:

  1. Misalignment   — cross-correlation shift between the two
                       sides of the seam. Non-zero means tiles don't
                       continue smoothly.
  2. Hue/luma jump  — mean-RGB difference between the two sides.
                       Non-zero means colour balance differs across
                       the seam (vignetting / per-tile auto-WB).
  3. Sharpness jump — Laplacian-variance ratio between the two sides.
                       Non-1 means one tile is markedly blurrier than
                       its neighbour at that boundary.

Outputs:
  <folder>_seams_overlay.jpg   canvas with bad seams marked
                                red=misalignment, green=hue jump,
                                blue=sharpness jump
  <folder>_seams.txt           text report ranked by each metric

Each QA signal is independent of the others:
  - Lighting/lens fixes (flat-field, gain match) should drive the
    HUE column to zero.
  - Per-tile focus stacking improvements should drive the SHARPNESS
    column to one (uniform).
  - Better registration drives the MISALIGNMENT column to zero.

When all three reach their ideal, the stitched output looks seamless.

Usage:
  uv run python seam_qa.py _stitched/CMN\\ 202.01\\ A_preview.jpg
  uv run python seam_qa.py _stitched/*_preview.jpg
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import laplace

Image.MAX_IMAGE_PIXELS = None


def _parse_coords(coords_path: Path) -> dict:
    return json.loads(coords_path.read_text())


def _key(name: str) -> tuple[int, int]:
    parts = name.split("_")
    return int(parts[1]), int(parts[3])


def _ncc_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Cross-correlation peak between same-shape bands a and b. Returns
    (shift_x, shift_y, peak_value). Shift is "how much b should move to
    match a"."""
    if a.shape != b.shape or a.size == 0:
        return 0.0, 0.0, 0.0
    a = a.astype(np.float32) - a.mean()
    b = b.astype(np.float32) - b.mean()
    if a.std() < 1.0 or b.std() < 1.0:
        return 0.0, 0.0, 0.0
    F1 = np.fft.rfft2(a)
    F2 = np.fft.rfft2(b)
    cc = np.fft.irfft2(F1 * F2.conj(), s=a.shape)
    cc_shifted = np.fft.fftshift(cc)
    h, w = cc_shifted.shape
    idx = int(np.argmax(cc_shifted))
    ry, rx = idx // w, idx % w
    sub_y = float(ry - h // 2)
    sub_x = float(rx - w // 2)
    # Parabolic sub-pixel
    if 0 < ry < h - 1:
        ym, y0, yp = float(cc_shifted[ry-1, rx]), float(cc_shifted[ry, rx]), float(cc_shifted[ry+1, rx])
        denom = ym - 2*y0 + yp
        if denom != 0:
            d = 0.5*(ym-yp)/denom
            if abs(d) < 1.0:
                sub_y += d
    if 0 < rx < w - 1:
        xm, x0, xp = float(cc_shifted[ry, rx-1]), float(cc_shifted[ry, rx]), float(cc_shifted[ry, rx+1])
        denom = xm - 2*x0 + xp
        if denom != 0:
            d = 0.5*(xm-xp)/denom
            if abs(d) < 1.0:
                sub_x += d
    peak = float(cc_shifted.max())
    return sub_x, sub_y, peak


def _hue_delta(a_rgb: np.ndarray, b_rgb: np.ndarray) -> tuple[float, float, float, float]:
    """Per-channel mean difference (a − b) and a single magnitude. The
    magnitude is the L2 norm of the per-channel delta. Returned as
    (dr, dg, db, mag)."""
    if a_rgb.size == 0 or b_rgb.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    ma = a_rgb.mean(axis=(0, 1))
    mb = b_rgb.mean(axis=(0, 1))
    d = ma - mb
    mag = float(np.linalg.norm(d))
    return float(d[0]), float(d[1]), float(d[2]), mag


def _sharpness(arr: np.ndarray) -> float:
    """Laplacian variance — standard local-sharpness measure. Higher
    means more high-frequency content (sharper)."""
    if arr.size == 0:
        return 0.0
    g = arr.mean(axis=2) if arr.ndim == 3 else arr
    lap = laplace(g.astype(np.float32))
    return float(lap.var())


def _measure_pair_misalignment(folder: Path, fname_a: str, fname_b: str,
                                ax: float, ay: float, bx: float, by: float,
                                scale_a: float, scale_b: float) -> tuple[float, float]:
    """Load both source tiles and measure the misalignment of their
    overlap region directly. Returns (shift_x, shift_y) in full-res
    pixels — peak of the cross-correlation surface within ±5 % of
    the smaller overlap dimension. Falls back to (0, 0) on errors.

    This is the *correct* alignment QA: the rendered canvas only
    shows ONE tile in each location (winner-take-all), so cross-
    correlating bands of the canvas mixes pixels from different tiles
    and produces nonsense.
    """
    pa = folder / fname_a
    pb = folder / fname_b
    if not pa.exists() or not pb.exists():
        return 0.0, 0.0
    try:
        with Image.open(pa) as im:
            ta = np.asarray(im.convert("L"), dtype=np.float32)
        with Image.open(pb) as im:
            tb = np.asarray(im.convert("L"), dtype=np.float32)
    except Exception:
        return 0.0, 0.0
    # Apply per-tile scale via PIL resize (cheap; we only need overlap).
    if abs(scale_a - 1.0) > 1e-3:
        new_w = max(1, int(round(ta.shape[1] * scale_a)))
        new_h = max(1, int(round(ta.shape[0] * scale_a)))
        with Image.open(pa) as im:
            ta = np.asarray(im.convert("L").resize((new_w, new_h), Image.Resampling.LANCZOS), dtype=np.float32)
    if abs(scale_b - 1.0) > 1e-3:
        new_w = max(1, int(round(tb.shape[1] * scale_b)))
        new_h = max(1, int(round(tb.shape[0] * scale_b)))
        with Image.open(pb) as im:
            tb = np.asarray(im.convert("L").resize((new_w, new_h), Image.Resampling.LANCZOS), dtype=np.float32)
    h_a, w_a = ta.shape
    h_b, w_b = tb.shape
    ox0 = max(ax, bx); ox1 = min(ax + w_a, bx + w_b)
    oy0 = max(ay, by); oy1 = min(ay + h_a, by + h_b)
    if ox1 - ox0 < 32 or oy1 - oy0 < 32:
        return 0.0, 0.0
    sa_x0 = max(0, int(round(ox0 - ax))); sa_x1 = min(w_a, int(round(ox1 - ax)))
    sa_y0 = max(0, int(round(oy0 - ay))); sa_y1 = min(h_a, int(round(oy1 - ay)))
    sb_x0 = max(0, int(round(ox0 - bx))); sb_x1 = min(w_b, int(round(ox1 - bx)))
    sb_y0 = max(0, int(round(oy0 - by))); sb_y1 = min(h_b, int(round(oy1 - by)))
    w_o = min(sa_x1 - sa_x0, sb_x1 - sb_x0)
    h_o = min(sa_y1 - sa_y0, sb_y1 - sb_y0)
    if w_o < 32 or h_o < 32:
        return 0.0, 0.0
    a_ovl = ta[sa_y0:sa_y0 + h_o, sa_x0:sa_x0 + w_o]
    b_ovl = tb[sb_y0:sb_y0 + h_o, sb_x0:sb_x0 + w_o]
    a_n = a_ovl - a_ovl.mean()
    b_n = b_ovl - b_ovl.mean()
    if a_n.std() < 1.0 or b_n.std() < 1.0:
        return 0.0, 0.0
    DS = 4 if max(h_o, w_o) > 1024 else 1
    if DS > 1:
        a_n = a_n[::DS, ::DS]
        b_n = b_n[::DS, ::DS]
    F1 = np.fft.rfft2(a_n)
    F2 = np.fft.rfft2(b_n)
    cc = np.fft.irfft2(F1 * F2.conj(), s=a_n.shape)
    cc_shifted = np.fft.fftshift(cc)
    sh, sw = cc_shifted.shape
    bound_full = max(20, int(0.05 * min(h_o, w_o)))
    b_ds = max(1, bound_full // DS)
    cy, cx = sh // 2, sw // 2
    win = cc_shifted[max(0, cy - b_ds): cy + b_ds + 1,
                      max(0, cx - b_ds): cx + b_ds + 1]
    if win.size == 0:
        return 0.0, 0.0
    i = int(np.argmax(win))
    wy, wx = i // win.shape[1], i % win.shape[1]
    sub_y = float(wy - b_ds) * DS
    sub_x = float(wx - b_ds) * DS
    return sub_x, sub_y


def measure_seams(image_path: Path, coords_path: Path | None = None,
                  band_w: int = 60,
                  flag_align_px: float = 2.0,
                  flag_hue_delta: float = 5.0,
                  flag_sharp_ratio: float = 1.5,
                  data_root: Path = Path("data")) -> int:
    """Measure 3 QA signals at every seam: misalignment (px), hue jump
    (mean-RGB delta), sharpness jump (lap-var ratio). Writes overlay +
    txt report. Returns count of seams flagged on ANY of the 3."""
    if coords_path is None:
        coords_path = image_path.parent / image_path.name
        for sfx in ("_full.tif", "_full.test.tif", "_preview.jpg", "_preview.test.jpg"):
            if image_path.name.endswith(sfx):
                base = image_path.name[: -len(sfx)]
                coords_path = image_path.parent / f"{base}_coords{'.test' if '.test' in sfx else ''}.json"
                break
    if not coords_path.exists():
        print(f"  no coords sidecar at {coords_path}", file=sys.stderr)
        return 0
    info = _parse_coords(coords_path)

    print(f"\n[{image_path.name}]")
    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        canvas_rgb = im.convert("RGB").copy()
    canvas = rgb.mean(axis=2)  # luminance proxy for NCC
    H, W = canvas.shape

    full_w0, full_h0 = info["tile_size"]
    # Scale from coords-canvas-space to actual image space (preview may
    # be much smaller than the full TIFF).
    coords_canvas_w = max(t["x"] + full_w0 * t["scale"] for t in info["tiles"].values())
    coords_canvas_h = max(t["y"] + full_h0 * t["scale"] for t in info["tiles"].values())
    sx = W / coords_canvas_w
    sy = H / coords_canvas_h
    print(f"  canvas {W}x{H}, scale_to_image=({sx:.4f}, {sy:.4f})")

    tiles = info["tiles"]
    by_grid = {_key(name): name for name in tiles}

    results: list[dict] = []

    # For each tile, look at its right (+col) and bottom (+row) neighbour.
    for (c, r), name_a in by_grid.items():
        ta = tiles[name_a]
        for dc, dr, axis in [(1, 0, "V"), (0, 1, "H")]:
            name_b = by_grid.get((c + dc, r + dr))
            if name_b is None:
                continue
            tb = tiles[name_b]
            # Tile extents in canvas coords
            ax0, ay0 = ta["x"], ta["y"]
            ax1 = ax0 + full_w0 * ta["scale"]
            ay1 = ay0 + full_h0 * ta["scale"]
            bx0, by0 = tb["x"], tb["y"]
            bx1 = bx0 + full_w0 * tb["scale"]
            by1 = by0 + full_h0 * tb["scale"]
            # Overlap rectangle
            ox0 = max(ax0, bx0); ox1 = min(ax1, bx1)
            oy0 = max(ay0, by0); oy1 = min(ay1, by1)
            if ox1 - ox0 < 8 or oy1 - oy0 < 8:
                continue
            # Map to image-pixel coords
            ix0 = max(0, int(round(ox0 * sx))); ix1 = min(W, int(round(ox1 * sx)))
            iy0 = max(0, int(round(oy0 * sy))); iy1 = min(H, int(round(oy1 * sy)))
            if ix1 - ix0 < 8 or iy1 - iy0 < 8:
                continue
            # The seam line is at the boundary inside the overlap. For a
            # vertical pair (right neighbour), the boundary is the line
            # x = (ax1 + bx0) / 2 (canvas-space). Sample a band of
            # width ``band_w`` (image-pixel) on each side.
            seam_ix = 0
            seam_iy = 0
            if axis == "V":
                seam_x_canvas = 0.5 * (ax1 + bx0)
                seam_ix = int(round(seam_x_canvas * sx))
                left_x0 = max(ix0, seam_ix - band_w)
                left_x1 = max(left_x0 + 1, seam_ix)
                right_x0 = min(seam_ix, ix1 - 1)
                right_x1 = min(ix1, seam_ix + band_w)
                w_each = min(left_x1 - left_x0, right_x1 - right_x0)
                if w_each < 8:
                    continue
                left = canvas[iy0:iy1, left_x1 - w_each: left_x1]
                right = canvas[iy0:iy1, right_x0: right_x0 + w_each]
                left_rgb = rgb[iy0:iy1, left_x1 - w_each: left_x1]
                right_rgb = rgb[iy0:iy1, right_x0: right_x0 + w_each]
                seam_pos_image = (seam_ix, (iy0 + iy1) // 2, ix0, iy0, ix1, iy1)
                a_rgb_band, b_rgb_band = left_rgb, right_rgb
                a_band, b_band = left, right
            else:
                seam_y_canvas = 0.5 * (ay1 + by0)
                seam_iy = int(round(seam_y_canvas * sy))
                top_y0 = max(iy0, seam_iy - band_w)
                top_y1 = max(top_y0 + 1, seam_iy)
                bot_y0 = min(seam_iy, iy1 - 1)
                bot_y1 = min(iy1, seam_iy + band_w)
                h_each = min(top_y1 - top_y0, bot_y1 - bot_y0)
                if h_each < 8:
                    continue
                top = canvas[top_y1 - h_each: top_y1, ix0:ix1]
                bot = canvas[bot_y0: bot_y0 + h_each, ix0:ix1]
                top_rgb = rgb[top_y1 - h_each: top_y1, ix0:ix1]
                bot_rgb = rgb[bot_y0: bot_y0 + h_each, ix0:ix1]
                seam_pos_image = ((ix0 + ix1) // 2, seam_iy, ix0, iy0, ix1, iy1)
                a_rgb_band, b_rgb_band = top_rgb, bot_rgb
                a_band, b_band = top, bot
            # Misalignment: load the source tiles and cross-correlate
            # their actual overlap regions. The previous attempt of
            # cross-correlating ADJACENT canvas bands was fundamentally
            # broken — adjacent bands are physically different pixels,
            # so their CC peak isn't at (0, 0).
            folder_dir = data_root / info["folder"]
            shift_x, shift_y = _measure_pair_misalignment(
                folder_dir, name_a, name_b,
                tiles[name_a]["x"], tiles[name_a]["y"],
                tiles[name_b]["x"], tiles[name_b]["y"],
                tiles[name_a]["scale"], tiles[name_b]["scale"],
            )
            mag = float(np.hypot(shift_x, shift_y))
            # Tile-interior hue jump: 60-px-wide bands flanking the
            # seam. Captures per-tile colour drift (lighting, vignetting,
            # auto-WB). Not affected by feather-band blending.
            dr, dg, db, hue_mag = _hue_delta(a_rgb_band, b_rgb_band)
            # Seam-line hue jump: ±4 px around the seam itself. Inside
            # the feather-band region, so directly measures whether the
            # blend healed the visible boundary step. Drops as
            # --feather-band increases when there's a real colour gap;
            # converges to the tile-interior value when the feather is
            # disabled or trivially small.
            SEAM_W = 4
            if axis == "V":
                left_seam = rgb[iy0:iy1, max(ix0, seam_ix - SEAM_W): seam_ix]
                right_seam = rgb[iy0:iy1, seam_ix: min(ix1, seam_ix + SEAM_W)]
            else:
                left_seam = rgb[max(iy0, seam_iy - SEAM_W): seam_iy, ix0:ix1]
                right_seam = rgb[seam_iy: min(iy1, seam_iy + SEAM_W), ix0:ix1]
            _, _, _, seam_hue_mag = _hue_delta(left_seam, right_seam)
            sharp_a = _sharpness(a_band)
            sharp_b = _sharpness(b_band)
            sharp_ratio = max(sharp_a, sharp_b) / max(1e-6, min(sharp_a, sharp_b)) if sharp_a > 0 and sharp_b > 0 else 1.0
            results.append({
                "pair": f"{name_a[:14]} -> {name_b[:14]}",
                "axis": axis,
                "dx": shift_x,
                "dy": shift_y,
                "mag": mag,
                "hue_dr": dr, "hue_dg": dg, "hue_db": db,
                "hue_mag": hue_mag,
                "seam_hue_mag": seam_hue_mag,
                "sharp_a": sharp_a, "sharp_b": sharp_b,
                "sharp_ratio": sharp_ratio,
                "seam_pos": seam_pos_image,
            })

    if not results:
        print(f"  no seams found")
        return 0

    # Flag set: any of the 4 signals exceeds its threshold.
    def _flag(r):
        return (r["mag"] > flag_align_px
                or r["hue_mag"] > flag_hue_delta
                or r["seam_hue_mag"] > flag_hue_delta
                or r["sharp_ratio"] > flag_sharp_ratio)
    flagged = [r for r in results if _flag(r)]
    n_align = sum(1 for r in results if r["mag"] > flag_align_px)
    n_hue = sum(1 for r in results if r["hue_mag"] > flag_hue_delta)
    n_seam_hue = sum(1 for r in results if r["seam_hue_mag"] > flag_hue_delta)
    n_sharp = sum(1 for r in results if r["sharp_ratio"] > flag_sharp_ratio)
    print(f"  measured {len(results)} seams; flagged: align={n_align} (>{flag_align_px}px) tile_hue={n_hue} (>{flag_hue_delta}) seam_hue={n_seam_hue} (>{flag_hue_delta}) sharp={n_sharp} (>{flag_sharp_ratio}x)")

    # Text report — 3 sections, each ranked by its own metric.
    txt_path = image_path.parent / f"{image_path.stem.replace('_full', '').replace('_preview', '')}_seams.txt"
    with txt_path.open("w") as f:
        f.write(f"# seam QA for {image_path.name}\n")
        f.write(f"# {len(results)} seams measured\n")
        f.write(f"# flag thresholds: align>{flag_align_px}px, hue>{flag_hue_delta}, sharp>{flag_sharp_ratio}x\n\n")

        f.write("## misalignment (registration error)\n")
        f.write("# pair  axis  |Δ|px  dx  dy\n")
        for r in sorted(results, key=lambda x: -x["mag"]):
            mark = "*" if r["mag"] > flag_align_px else " "
            f.write(f"{mark} {r['pair']:<32}  {r['axis']}  |Δ|={r['mag']:6.2f}px  Δx={r['dx']:+6.2f}  Δy={r['dy']:+6.2f}\n")

        f.write("\n## tile-interior hue/luma jump (lighting / vignetting / WB)\n")
        f.write("# pair  axis  |ΔRGB|  ΔR  ΔG  ΔB\n")
        for r in sorted(results, key=lambda x: -x["hue_mag"]):
            mark = "*" if r["hue_mag"] > flag_hue_delta else " "
            f.write(f"{mark} {r['pair']:<32}  {r['axis']}  |ΔRGB|={r['hue_mag']:6.2f}  ΔR={r['hue_dr']:+6.2f}  ΔG={r['hue_dg']:+6.2f}  ΔB={r['hue_db']:+6.2f}\n")

        f.write("\n## seam-line hue jump (visible boundary step, ±4 px around seam)\n")
        f.write("# Drops as --feather-band increases when there's a real colour gap;\n")
        f.write("# converges to tile-interior value when feather is disabled.\n")
        f.write("# pair  axis  |ΔRGB|\n")
        for r in sorted(results, key=lambda x: -x["seam_hue_mag"]):
            mark = "*" if r["seam_hue_mag"] > flag_hue_delta else " "
            f.write(f"{mark} {r['pair']:<32}  {r['axis']}  |ΔRGB|={r['seam_hue_mag']:6.2f}\n")

        f.write("\n## sharpness jump (focus drift between tiles)\n")
        f.write("# pair  axis  ratio(max/min)  lap_var_a  lap_var_b\n")
        for r in sorted(results, key=lambda x: -x["sharp_ratio"]):
            mark = "*" if r["sharp_ratio"] > flag_sharp_ratio else " "
            f.write(f"{mark} {r['pair']:<32}  {r['axis']}  ratio={r['sharp_ratio']:5.2f}  a={r['sharp_a']:8.1f}  b={r['sharp_b']:8.1f}\n")
    print(f"  wrote {txt_path.name}")

    # Overlay: draw seam lines colour-coded by signal type.
    #   red   = misalignment
    #   green = hue jump
    #   blue  = sharpness jump
    # Same seam can be flagged on multiple signals; we draw layers.
    overlay = canvas_rgb.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    def _alpha(value, threshold, headroom_factor=3.0):
        excess = max(0.0, value - threshold)
        return int(min(255, 80 + 175 * min(1.0, excess / (headroom_factor * threshold))))
    for r in results:
        sx_, sy_, ox0, oy0, ox1, oy1 = r["seam_pos"]
        if r["axis"] == "V":
            line_xy = [(sx_, oy0), (sx_, oy1)]
        else:
            line_xy = [(ox0, sy_), (ox1, sy_)]
        if r["mag"] > flag_align_px:
            draw.line(line_xy, fill=(255, 0, 0, _alpha(r["mag"], flag_align_px)), width=5)
        if r["hue_mag"] > flag_hue_delta:
            draw.line(line_xy, fill=(0, 220, 0, _alpha(r["hue_mag"], flag_hue_delta)), width=3)
        if r["sharp_ratio"] > flag_sharp_ratio:
            draw.line(line_xy, fill=(0, 100, 255, _alpha(r["sharp_ratio"], flag_sharp_ratio, 2.0)), width=2)
    out_path = image_path.parent / f"{image_path.stem.replace('_full', '').replace('_preview', '')}_seams_overlay.jpg"
    # JPEG hard limit is 65535 px on each axis, and PIL's encoder also
    # struggles before that on extremely wide canvases (BPN305.02B
    # produces a 69498-wide overlay). Downsample to a viewable max so
    # save always succeeds; the overlay is for eyeballing seams, not
    # lossless reproduction.
    MAX_OVERLAY = 16384
    ow, oh = overlay.size
    if max(ow, oh) > MAX_OVERLAY:
        s = MAX_OVERLAY / max(ow, oh)
        overlay = overlay.resize((max(1, int(ow * s)), max(1, int(oh * s))), Image.Resampling.LANCZOS)
    overlay.save(out_path, format="JPEG", quality=85)
    print(f"  wrote {out_path.name}")
    return len(flagged)


_ALIGN_LINE = re.compile(r"^[*\s]\s+\S.*\s\|Δ\|=\s*([\d.]+)px\s+Δx=\s*([+\-]?[\d.]+)\s+Δy=\s*([+\-]?[\d.]+)")
_HUE_LINE = re.compile(r"^[*\s]\s+\S.*\s\|ΔRGB\|=\s*([\d.]+)")
_SHARP_LINE = re.compile(r"^[*\s]\s+\S.*\sratio=\s*([\d.]+)\s+a=\s*([\d.]+)\s+b=\s*([\d.]+)")


def _summarize_one(seams_path: Path) -> dict | None:
    """Parse a previously-written _seams.txt into a stats dict.
    Used by the --summary aggregation; returns None if the file isn't a
    seam_qa report or sections couldn't be located."""
    try:
        text = seams_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    lines = text.splitlines()
    section = None
    align: list[float] = []
    tile_hue: list[float] = []
    seam_hue: list[float] = []
    sharp: list[float] = []
    for line in lines:
        if line.startswith("## misalignment"):
            section = "align"; continue
        if line.startswith("## tile-interior"):
            section = "tile_hue"; continue
        if line.startswith("## seam-line"):
            section = "seam_hue"; continue
        if line.startswith("## sharpness"):
            section = "sharp"; continue
        if not line.strip() or line.startswith("#"):
            continue
        if section == "align":
            m = _ALIGN_LINE.match(line)
            if m: align.append(float(m.group(1)))
        elif section == "tile_hue":
            m = _HUE_LINE.match(line)
            if m: tile_hue.append(float(m.group(1)))
        elif section == "seam_hue":
            m = _HUE_LINE.match(line)
            if m: seam_hue.append(float(m.group(1)))
        elif section == "sharp":
            m = _SHARP_LINE.match(line)
            if m: sharp.append(float(m.group(1)))
    if not align:
        return None

    # Look up specimen + tag from the matching _coords.json. The 'folder'
    # field is the canonical specimen name; everything between that
    # prefix and '_seams.txt' is the user's --tag.
    base = seams_path.name[: -len("_seams.txt")]
    coords = seams_path.parent / f"{base}_coords.json"
    specimen = base
    tag = ""
    if coords.exists():
        try:
            info = json.loads(coords.read_text())
            specimen = info.get("folder", base)
            if base.startswith(specimen):
                tag = base[len(specimen):].lstrip("_")
        except Exception:
            pass

    s_sorted = sorted(align)
    p90_idx = int(0.9 * (len(s_sorted) - 1))
    return {
        "path": str(seams_path),
        "specimen": specimen,
        "tag": tag or "(default)",
        "n": len(align),
        "align_max": max(align),
        "align_p90": s_sorted[p90_idx],
        "align_med": s_sorted[len(s_sorted) // 2],
        "align_mean": sum(align) / len(align),
        "n_align_2": sum(1 for v in align if v > 2.0),
        "n_align_10": sum(1 for v in align if v > 10.0),
        "n_align_30": sum(1 for v in align if v > 30.0),
        "tile_hue_max": max(tile_hue) if tile_hue else 0.0,
        "seam_hue_max": max(seam_hue) if seam_hue else 0.0,
        "sharp_max": max(sharp) if sharp else 0.0,
    }


def print_summary(seam_paths: list[Path], sort_by: str = "specimen") -> None:
    """One-line-per-run comparison table across all _seams.txt inputs.
    Sorted by specimen+tag (default) or any align metric for ranking."""
    rows = [r for r in (_summarize_one(p) for p in seam_paths) if r is not None]
    if not rows:
        print("(no parseable _seams.txt files)", file=sys.stderr)
        return
    sort_key = {
        "specimen": lambda r: (r["specimen"], r["tag"]),
        "p90": lambda r: r["align_p90"],
        "max": lambda r: r["align_max"],
        "median": lambda r: r["align_med"],
        "mean": lambda r: r["align_mean"],
        "flagged": lambda r: -r["n_align_2"],  # most-flagged first
    }.get(sort_by, lambda r: (r["specimen"], r["tag"]))
    rows.sort(key=sort_key)

    sp_w = max(8, max(len(r["specimen"]) for r in rows))
    tg_w = max(7, max(len(r["tag"]) for r in rows))
    hdr = (
        f"{'specimen':<{sp_w}}  {'tag':<{tg_w}}  "
        f"{'n':>3}  {'max':>7}  {'p90':>7}  {'mean':>6}  {'med':>5}  "
        f"{'>2px':>5}  {'>10px':>6}  {'>30px':>6}  "
        f"{'hue_t':>6}  {'hue_s':>6}  {'sharp':>5}"
    )
    print()
    print(hdr)
    print("-" * len(hdr))
    last_specimen = None
    for r in rows:
        if last_specimen is not None and r["specimen"] != last_specimen and sort_by == "specimen":
            print()  # blank line between specimen groups
        print(
            f"{r['specimen']:<{sp_w}}  {r['tag']:<{tg_w}}  "
            f"{r['n']:>3}  "
            f"{r['align_max']:>7.1f}  {r['align_p90']:>7.1f}  "
            f"{r['align_mean']:>6.1f}  {r['align_med']:>5.1f}  "
            f"{r['n_align_2']:>5}  {r['n_align_10']:>6}  {r['n_align_30']:>6}  "
            f"{r['tile_hue_max']:>6.1f}  {r['seam_hue_max']:>6.1f}  {r['sharp_max']:>5.1f}"
        )
        last_specimen = r["specimen"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="Stitched images (TIFF or JPEG previews) with sibling _coords.json. With --summary-only, pass _seams.txt files instead.")
    ap.add_argument("--band-width", type=int, default=60, help="Pixels of the each-side seam band (image px). Default 60.")
    ap.add_argument("--align-threshold", type=float, default=2.0, help="Misalignment threshold (px). Default 2.0.")
    ap.add_argument("--hue-threshold", type=float, default=5.0, help="Hue/luma jump threshold (mean RGB Δ). Default 5.0.")
    ap.add_argument("--sharp-threshold", type=float, default=1.5, help="Sharpness ratio threshold (max/min lap-var). Default 1.5.")
    ap.add_argument("--data-root", default="data", help="Root dir holding source-tile folders (default ./data).")
    ap.add_argument("--summary", action="store_true", help="After measuring, print a one-line-per-run comparison table grouped by specimen and tag. Useful for parameter sweeps.")
    ap.add_argument("--summary-only", action="store_true", help="Skip measurement; just parse existing _seams.txt files passed as positional args and print the comparison table. Lets you re-aggregate without re-running QA.")
    ap.add_argument("--sort-by", choices=["specimen", "p90", "max", "median", "mean", "flagged"], default="specimen", help="Summary table sort key. 'specimen' groups variants of the same sample; 'p90'/'max'/'median'/'mean' rank by misalignment; 'flagged' ranks by count of seams over the align threshold.")
    args = ap.parse_args()

    if args.summary_only:
        # Inputs are _seams.txt files directly.
        paths = [Path(p) for p in args.images if Path(p).exists()]
        for p in args.images:
            if not Path(p).exists():
                print(f"missing: {p}", file=sys.stderr)
        print_summary(paths, sort_by=args.sort_by)
        return

    total = 0
    seam_paths: list[Path] = []
    for path_str in args.images:
        p = Path(path_str)
        if p.exists():
            total += measure_seams(
                p, band_w=args.band_width,
                flag_align_px=args.align_threshold,
                flag_hue_delta=args.hue_threshold,
                flag_sharp_ratio=args.sharp_threshold,
                data_root=Path(args.data_root),
            )
            # Track the _seams.txt we just wrote for the summary pass.
            stem = p.stem.replace('_full', '').replace('_preview', '')
            seam_paths.append(p.parent / f"{stem}_seams.txt")
        else:
            print(f"missing: {p}", file=sys.stderr)
    print(f"\n{total} flagged seams across {len(args.images)} image(s)")
    if args.summary:
        print_summary(seam_paths, sort_by=args.sort_by)


if __name__ == "__main__":
    main()
