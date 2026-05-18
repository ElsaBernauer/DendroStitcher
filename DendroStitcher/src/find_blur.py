#!/usr/bin/env python3
"""
find_blur.py — flag localized blur patches in a stitched image.

Useful for QA after stitching: highlights regions where image sharpness
drops well below the surrounding area (e.g. seam zones where two
slightly-misaligned tiles were averaged together).

Method:
  1. Compute the variance of the image Laplacian in a small sliding
     window. This is the standard local-sharpness measure: high values
     in textured / detailed areas, low values in smooth / blurred ones.
  2. Compute the same measure in a larger context window around each
     pixel.
  3. The ratio (local / context) is the *relative* sharpness drop --
     low only where a small region is blurrier than its surroundings.
     Pure absolute thresholding would also flag uniformly smooth
     backgrounds (clear glass, blank sky), which usually aren't the
     artifact you're hunting.
  4. Threshold the ratio at the configured low percentile, find
     connected components, save a heatmap overlay + a bounding-box
     list (in full-resolution coordinates) for inspection.

Outputs (per input image, written to --out):
  <stem>_blur_heatmap.jpg   red overlay on the input where blur is detected
  <stem>_blur_regions.txt   "# x0 y0 x1 y1 area_pixels" rows for each cluster

Originals are read-only. Default processing happens at <=4096 px on the
long side for speed; bounding boxes are scaled back to original pixel
coordinates so they're directly usable in image viewers.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from PIL.Image import Resampling
from scipy.ndimage import binary_opening, gaussian_filter1d, label, laplace, uniform_filter

Image.MAX_IMAGE_PIXELS = None
LANCZOS = Resampling.LANCZOS


def find_blur(
    image_path: Path,
    out_dir: Path,
    *,
    proc_max_side: int = 4096,
    local_win_pct: float = 0.006,
    context_win_pct: float = 0.05,
    flag_percentile: float = 5.0,
    min_area_pct: float = 0.0001,
) -> int:
    if not image_path.exists():
        print(f"missing: {image_path}", file=sys.stderr)
        return 0

    print(f"\n[{image_path.name}]")
    with Image.open(image_path) as im:
        full_w, full_h = im.size
        # Downsample for processing speed; scale back boxes at the end
        scale = min(1.0, proc_max_side / max(full_w, full_h))
        proc_size = (max(8, int(full_w * scale)), max(8, int(full_h * scale)))
        gray = np.asarray(im.convert("L").resize(proc_size, LANCZOS), dtype=np.float32)
    h, w = gray.shape
    local_win = max(5, int(min(h, w) * local_win_pct))
    context_win = max(local_win + 4, int(min(h, w) * context_win_pct))

    # Local variance of Laplacian = sharpness map. Var(X) = E[X^2] - E[X]^2.
    lap = laplace(gray)
    lap2 = lap * lap
    sharp = uniform_filter(lap2, size=local_win) - uniform_filter(lap, size=local_win) ** 2
    sharp = np.maximum(sharp, 0.0)

    # Sharpness drop = max of (local-context drop, global-median drop).
    #   * Local drop catches *narrow band* blur (a seam): the surrounding
    #     area is sharp, so a small-window context sits above the strip.
    #   * Global drop catches *large region* blur (e.g. half the image is
    #     blurry): a small-window context inside the blurry zone is itself
    #     low, so the local drop saturates to zero. Comparing to the
    #     image-wide median sharpness recovers the wide region.
    # Both drops are clipped at >=0 so uniformly-flat backgrounds (sharp
    # ~ 0 everywhere) yield no false positives.
    context = uniform_filter(sharp, size=context_win)
    high_ref = float(np.percentile(sharp, 90))  # the "this image at its best"
    local_drop = np.maximum(context - sharp, 0.0)
    global_drop = np.maximum(high_ref - sharp, 0.0)
    drop = np.maximum(local_drop, global_drop)

    # Threshold the *drop* (not relative sharpness). Speckle in textured
    # areas tends to have small, isolated drops; coherent blur patches have
    # large drops that span many pixels.
    drop_thresh = float(np.percentile(drop, 100.0 - flag_percentile))
    blur_mask_raw = drop > drop_thresh

    # Morphological opening removes single-pixel speckle while preserving
    # band-shaped seam zones (which are wider than the structuring element).
    open_radius = max(1, local_win // 4)
    se = np.ones((2 * open_radius + 1, 2 * open_radius + 1), dtype=bool)
    blur_mask = binary_opening(blur_mask_raw, structure=se)
    print(
        f"  size proc={w}x{h}  local_win={local_win}px  context_win={context_win}px  "
        f"drop_thresh={drop_thresh:.2f}  open_r={open_radius}px"
    )

    # Connected components -> bounding boxes
    lbl, _n = label(blur_mask)
    if lbl.max() == 0:
        print("  no blur clusters found")
        regions: list[tuple[int, int, int, int, int]] = []
    else:
        # Histogram of labels gives areas without find_objects.
        areas_proc = np.bincount(lbl.ravel())
        min_area_proc = max(8, int(h * w * min_area_pct))
        keep_ids = np.where(areas_proc[1:] >= min_area_proc)[0] + 1
        regions = []
        for lid in keep_ids:
            ys, xs = np.where(lbl == lid)
            y0 = int(ys.min()); y1 = int(ys.max()) + 1
            x0 = int(xs.min()); x1 = int(xs.max()) + 1
            # Map proc coords back to full-resolution coords.
            sx = full_w / w; sy = full_h / h
            regions.append((
                int(x0 * sx), int(y0 * sy),
                int(x1 * sx), int(y1 * sy),
                int(areas_proc[lid] * sx * sy),
            ))
        # Sort by area, biggest first.
        regions.sort(key=lambda r: -r[4])
        print(f"  {len(regions)} cluster{'s' if len(regions) != 1 else ''} "
              f">= {min_area_pct*100:.2f}% of image (full-res coords):")
        for x0, y0, x1, y1, area in regions[:10]:
            print(f"    bbox=({x0},{y0})-({x1},{y1}) area={area}px")
        if len(regions) > 10:
            print(f"    (+ {len(regions) - 10} smaller clusters)")

    # ---- Directional seam-band detection -----------------------------------
    # Stitch-blur in textured wood doesn't appear as a 2D blob (which the
    # drop metric above catches). It appears as a THIN HORIZONTAL OR
    # VERTICAL BAND of reduced sharpness. Detect those directly: take the
    # row-mean (or column-mean) of the sharpness map, find rows/columns
    # whose mean is significantly below their local-row-context, mark
    # them as seam bands. A single bad row is identified even when the
    # absolute drop is too small to register in the 2D drop metric.
    row_profile = sharp.mean(axis=1)
    col_profile = sharp.mean(axis=0)
    row_sigma = max(5, h // 50)
    col_sigma = max(5, w // 50)
    row_context = gaussian_filter1d(row_profile, sigma=row_sigma)
    col_context = gaussian_filter1d(col_profile, sigma=col_sigma)
    row_drop = np.maximum(row_context - row_profile, 0.0)
    col_drop = np.maximum(col_context - col_profile, 0.0)
    # Threshold: rows/cols that drop more than 2 std below their local
    # context. With n samples (rows or cols), 2-sigma rule flags ~2.5%
    # outliers in a Gaussian-noise model; for real seam bands, multiple
    # adjacent rows often cross the bar so the report shows a band.
    def _seam_indices(drop: np.ndarray) -> np.ndarray:
        if drop.size == 0 or drop.max() <= 0:
            return np.array([], dtype=int)
        thr = float(np.median(drop) + 2.0 * drop.std())
        return np.where(drop > thr)[0]
    seam_rows = _seam_indices(row_drop)
    seam_cols = _seam_indices(col_drop)
    print(f"  directional seams: {len(seam_rows)} rows, {len(seam_cols)} cols flagged")
    # Cluster contiguous indices into bands and report each band's
    # centre + thickness in full-resolution coords.
    sx_full = full_w / w; sy_full = full_h / h
    def _cluster_runs(idxs: np.ndarray) -> list[tuple[int, int]]:
        if len(idxs) == 0: return []
        runs = []
        start = prev = int(idxs[0])
        for i in idxs[1:]:
            i = int(i)
            if i == prev + 1:
                prev = i
            else:
                runs.append((start, prev))
                start = prev = i
        runs.append((start, prev))
        return runs
    row_bands = _cluster_runs(seam_rows)
    col_bands = _cluster_runs(seam_cols)
    if row_bands:
        print(f"  horizontal seam bands (full-res y, thickness):")
        for s, e in row_bands[:20]:
            cy = int(((s + e) / 2) * sy_full)
            thick = int((e - s + 1) * sy_full)
            print(f"    y={cy}  thickness={thick}px")
    if col_bands:
        print(f"  vertical seam bands (full-res x, thickness):")
        for s, e in col_bands[:20]:
            cx = int(((s + e) / 2) * sx_full)
            thick = int((e - s + 1) * sx_full)
            print(f"    x={cx}  thickness={thick}px")

    # Heatmap: tint blur areas red over the grayscale base
    base = np.stack([gray, gray, gray], axis=-1).astype(np.float32)
    base[blur_mask, 0] = np.minimum(base[blur_mask, 0] + 110, 255)
    base[blur_mask, 1] = np.maximum(base[blur_mask, 1] - 60, 0)
    base[blur_mask, 2] = np.maximum(base[blur_mask, 2] - 60, 0)
    # Also overlay yellow lines on detected seam rows/columns so they
    # stand out against the grayscale wood.
    for s, e in row_bands:
        base[s : e + 1, :, 0] = np.minimum(base[s : e + 1, :, 0] + 80, 255)
        base[s : e + 1, :, 1] = np.minimum(base[s : e + 1, :, 1] + 80, 255)
        base[s : e + 1, :, 2] = np.maximum(base[s : e + 1, :, 2] - 40, 0)
    for s, e in col_bands:
        base[:, s : e + 1, 0] = np.minimum(base[:, s : e + 1, 0] + 80, 255)
        base[:, s : e + 1, 1] = np.minimum(base[:, s : e + 1, 1] + 80, 255)
        base[:, s : e + 1, 2] = np.maximum(base[:, s : e + 1, 2] - 40, 0)
    heat_path = out_dir / f"{image_path.stem}_blur_heatmap.jpg"
    Image.fromarray(base.clip(0, 255).astype(np.uint8)).save(
        heat_path, quality=85, optimize=True, progressive=True
    )
    print(f"  wrote {heat_path.name}")

    # Bounding-box list
    txt_path = out_dir / f"{image_path.stem}_blur_regions.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"# blur regions in {image_path.name}\n")
        f.write(f"# detector: variance-of-Laplacian sharpness drop > {drop_thresh:.2f}\n")
        f.write(f"# x0 y0 x1 y1 area_pixels\n")
        for x0, y0, x1, y1, area in regions:
            f.write(f"{x0} {y0} {x1} {y1} {area}\n")
    print(f"  wrote {txt_path.name}")
    return len(regions)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("inputs", nargs="+", help="Image files to scan (TIFF, JPG, PNG, ...)")
    ap.add_argument("--out", default="_stitched", help="Output directory (default: ./_stitched)")
    ap.add_argument(
        "--proc-max-side", type=int, default=4096,
        help="Downsample so the long side is at most this many pixels (default 4096). "
             "Bounding boxes are scaled back to full-resolution coordinates.",
    )
    ap.add_argument(
        "--local-win-pct", type=float, default=0.006,
        help="Local sharpness window as fraction of the shorter image dim "
             "(default 0.006 -- about 25 px at 4096-wide working res).",
    )
    ap.add_argument(
        "--context-win-pct", type=float, default=0.05,
        help="Context window for the relative-sharpness ratio "
             "(default 0.05 -- about 200 px at working res).",
    )
    ap.add_argument(
        "--flag-percentile", type=float, default=10.0,
        help="Top percentile of sharpness-drop magnitudes flagged (default 10%%). "
             "Higher = more aggressive (good when much of the image is blurry); "
             "lower = stricter (good when only narrow seam bands are suspect).",
    )
    ap.add_argument(
        "--min-area-pct", type=float, default=0.001,
        help="Smallest cluster reported, as fraction of working-res image area "
             "(default 0.001 = 0.1%%). Larger filters out speckle.",
    )
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for inp in args.inputs:
        total += find_blur(
            Path(inp), out_dir,
            proc_max_side=args.proc_max_side,
            local_win_pct=args.local_win_pct,
            context_win_pct=args.context_win_pct,
            flag_percentile=args.flag_percentile,
            min_area_pct=args.min_area_pct,
        )
    print(f"\nDone. {total} clusters across {len(args.inputs)} image(s).")


if __name__ == "__main__":
    main()
