"""canvas.py — canvas builders + lossless TIFF / preview JPEG writers.

Two compositing modes share a tile-decode pipeline:
  - winner-take-all (default): each canvas pixel comes from the tile
    whose centre is nearest. No averaging — sharp output, but raw
    seams visible if registration is imperfect.
  - feather: pyramid-weighted average across overlapping tiles. Hides
    small registration errors at the cost of slight blur in the seam
    band. ``--feather-power`` controls how concentrated the blend is.
  - hard: diagnostic only. Last-painted-wins paste.

Saving:
  - ``save_full`` writes the full canvas as TIFF (deflate, BigTIFF
    when above the 4 GB classic-TIFF limit).
  - ``save_preview`` iteratively reduces dimension and JPEG quality
    until the file fits the byte target (default 8 MB).
  - ``verify`` reopens both files and confirms decodability.
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from PIL.Image import Resampling
from scipy.ndimage import gaussian_filter

LANCZOS = Resampling.LANCZOS


class ProgressBar:
    """Stderr progress indicator: ASCII bar, i/n counts, elapsed/ETA.

    Designed to coexist with the stitcher's stdout `log()` channel: bar
    redraws use \\r on a TTY (no log spam) and degrade to one line per
    update on non-TTY (CI logs, redirected stderr) so progress is still
    visible there. Final close() emits a newline so subsequent log
    output starts on a fresh line."""

    def __init__(self, total: int, prefix: str = "", width: int = 24):
        self.total = max(1, int(total))
        self.prefix = prefix
        self.width = width
        self.start = time.time()
        self.n = 0
        self._tty = sys.stderr.isatty()
        self._last_redraw = 0.0
        self._closed = False

    def update(self, postfix: str = "") -> None:
        self.n += 1
        now = time.time()
        # Throttle TTY redraws to ~30 Hz; always render the final tick.
        if self._tty and now - self._last_redraw < 0.033 and self.n < self.total:
            return
        self._last_redraw = now
        self._render(postfix)

    def _render(self, postfix: str = "") -> None:
        frac = self.n / self.total
        filled = int(self.width * frac)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = time.time() - self.start
        if 0 < self.n < self.total:
            eta = elapsed * (self.total - self.n) / self.n
            time_str = f"{elapsed:5.1f}s<{eta:5.1f}s"
        else:
            time_str = f"{elapsed:5.1f}s"
        line = f"  {self.prefix} [{bar}] {self.n}/{self.total} {time_str}"
        if postfix:
            line += f"  {postfix}"
        if self._tty:
            sys.stderr.write("\r" + line + "\x1b[K")
            sys.stderr.flush()
        else:
            sys.stderr.write(line + "\n")
            sys.stderr.flush()

    def close(self, summary: str = "") -> None:
        if self._closed:
            return
        self._closed = True
        if self.n < self.total:
            self.n = self.total
        self._render(summary)
        if self._tty:
            sys.stderr.write("\n")
            sys.stderr.flush()

    def __enter__(self) -> "ProgressBar":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False


def _pyramid_weight(h: int, w: int, power: float = 4.0) -> np.ndarray:
    # Normalised distance-from-nearest-edge raised to a power. Higher powers
    # concentrate the blend into a thin band around the seam, leaving tile
    # centres at native source resolution. Computed in float64 then clamped
    # to a tiny positive value before float32 cast so the edge weight cannot
    # underflow to zero -- otherwise corner pixels in tiles with no overlap
    # neighbour divide by ~0 and read black.
    yy = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float64) + 1.0
    xx = np.minimum(np.arange(w), np.arange(w)[::-1]).astype(np.float64) + 1.0
    w_lin = np.minimum(yy[:, None], xx[None, :])
    w_norm = w_lin / w_lin.max()
    return np.maximum(w_norm ** power, 1e-20).astype(np.float32)



def _build_canvas_winner(folder: Path, coords: dict, downsample: int, seam_sigma: float, flat_field: np.ndarray | None, tile_gains: dict | None, log, tile_scales: dict | None = None, feather_band: int = 0) -> np.ndarray:
    """Winner-take-all: each canvas pixel comes from the single tile whose
    pyramid weight (== distance to nearest tile edge) is highest at that
    location. No averaging of overlapping tiles. After painting, the very
    thin Voronoi-boundary lines between adjacent tile regions are softened
    with a small gaussian -- only at the boundary pixels, so the rest of the
    canvas is bit-exact source data.

    Memory is much lighter than averaging blend (~8 GB peak vs ~16 GB)."""
    items = []
    for fname, (x, y) in coords.items():
        path = folder / fname
        if not path.exists():
            log(f"  WARN: missing tile {fname}")
            continue
        s = (tile_scales or {}).get(fname, 1.0)
        items.append((fname, x / downsample, y / downsample, path, s))
    if not items:
        raise RuntimeError(f"No tiles found for {folder}")

    with Image.open(items[0][3]) as im:
        tw_full, th_full = im.size
    tw_base, th_base = tw_full // downsample, th_full // downsample

    min_x = min(it[1] for it in items)
    min_y = min(it[2] for it in items)
    items = [(n, x - min_x, y - min_y, p, s) for n, x, y, p, s in items]

    canvas_w = int(np.ceil(max(it[1] + tw_base * it[4] for it in items)))
    canvas_h = int(np.ceil(max(it[2] + th_base * it[4] for it in items)))
    s_min = min(it[4] for it in items)
    s_max = max(it[4] for it in items)
    log(f"      canvas {canvas_w} × {canvas_h} px ({len(items)} tiles)")
    _debug = getattr(log, "debug", log)
    _debug(
        f"  canvas detail: tile {tw_base}x{th_base}, downsample={downsample}, "
        f"mode=winner-take-all, seam_sigma={seam_sigma}, "
        f"scale range [{s_min:.4f}, {s_max:.4f}]"
    )

    items.sort(key=lambda it: (it[2], it[1]))
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    best_w = np.full((canvas_h, canvas_w), -1.0, dtype=np.float32)
    tile_id = np.zeros((canvas_h, canvas_w), dtype=np.uint16)

    weight_cache: dict[tuple[int, int], np.ndarray] = {}

    # Producer-consumer: a thread pool decodes (and post-processes) tiles
    # in parallel; the main thread paints them into the shared canvas
    # serially in row-major order. JPEG decode is the dominant cost per
    # tile, and PIL releases the GIL during decode so threads scale.
    from concurrent.futures import ThreadPoolExecutor as _TPE

    def _prepare_tile(item):
        fname, x, y, path, s = item
        tw = max(1, int(round(tw_base * s)))
        th = max(1, int(round(th_base * s)))
        with Image.open(path) as im:
            im = im.convert("RGB")
            if (tw, th) != (tw_full, th_full):
                im = im.resize((tw, th), LANCZOS)
            arr = np.asarray(im)
        if flat_field is not None or tile_gains is not None:
            arr_f = arr.astype(np.float32)
            if flat_field is not None and arr_f.shape[:2] == flat_field.shape[:2]:
                arr_f = arr_f * flat_field
            if tile_gains is not None and fname in tile_gains:
                aff = tile_gains[fname]
                arr_f = arr_f * aff[:3] + aff[3:]
            arr = arr_f.clip(0, 255).astype(np.uint8)
        return fname, x, y, tw, th, arr

    _ex = _TPE(max_workers=min(8, len(items)))
    futures = [_ex.submit(_prepare_tile, it) for it in items]

    # Cache decoded (resized + flat-field/gain-applied) tile arrays so the
    # feather-band pass below can reuse them instead of re-decoding the JPEG.
    tile_arr_cache: dict[str, np.ndarray] = {}
    bar = ProgressBar(len(futures), prefix="paint")
    try:
        for idx, fut in enumerate(futures, start=1):
            fname, x, y, tw, th, arr = fut.result()
            tile_arr_cache[fname] = arr
            # Per-shape pyramid weight (cached: usually only 1-2 shapes in play).
            key = (th, tw)
            if key not in weight_cache:
                yy = np.minimum(np.arange(th), np.arange(th)[::-1]).astype(np.float32) + 1.0
                xx = np.minimum(np.arange(tw), np.arange(tw)[::-1]).astype(np.float32) + 1.0
                weight_cache[key] = np.minimum(yy[:, None], xx[None, :])
            weight_full = weight_cache[key]
            x_i = max(0, int(round(x)))
            y_i = max(0, int(round(y)))
            x2 = min(x_i + tw, canvas_w)
            y2 = min(y_i + th, canvas_h)
            sub_arr = arr[: y2 - y_i, : x2 - x_i]
            sub_w = weight_full[: y2 - y_i, : x2 - x_i]
            region_w = best_w[y_i:y2, x_i:x2]
            mask = sub_w > region_w
            np.copyto(canvas[y_i:y2, x_i:x2], sub_arr, where=mask[..., None])
            np.copyto(region_w, sub_w, where=mask)
            np.copyto(tile_id[y_i:y2, x_i:x2], np.uint16(idx), where=mask)
            bar.update()
    finally:
        bar.close()
        _ex.shutdown()

    # Boundary pixel mask: tile_id differs from any 4-neighbour. Used by
    # both seam_sigma (gaussian smoothing) and feather_band (pyramid-
    # weighted re-render). Computed once and reused.
    b = np.zeros_like(tile_id, dtype=bool)
    b[:-1, :] |= tile_id[:-1, :] != tile_id[1:, :]
    b[1:, :] |= tile_id[:-1, :] != tile_id[1:, :]
    b[:, :-1] |= tile_id[:, :-1] != tile_id[:, 1:]
    b[:, 1:] |= tile_id[:, :-1] != tile_id[:, 1:]
    boundary_count = int(b.sum())

    if feather_band > 0 and boundary_count > 0:
        # Hybrid seam-band feather: within `feather_band` px of any
        # tile boundary, replace winner-take-all with a pyramid-weighted
        # average across all tiles that cover the pixel. Pyramid weight
        # is the same distance-to-nearest-edge function as the Voronoi
        # arbiter, so corner/edge pixels of contributing tiles count
        # less than centre pixels — the user's idea exactly: vignetted
        # tile edges contribute less to the final colour, healing
        # hue jumps and lens dimming at the seam without affecting
        # tile interiors (those stay bit-exact, sharp).
        #
        # Implementation note: a dense accum buffer at canvas size
        # would be ~10 GB (out-of-memory for big canvases). We instead
        # store per-band-pixel accum/wsum SPARSELY: 1D arrays indexed
        # by the band pixel list. Memory is O(band_pixels) instead of
        # O(canvas_pixels), even though the band's bounding box is the
        # whole canvas (seams are everywhere on a 4-connected grid).
        getattr(log, "debug", log)(f"  feather band: {feather_band}px around {boundary_count} boundary pixels")
        # Dilate boundary by feather_band
        band_mask = b.copy()
        for _ in range(feather_band):
            tmp = band_mask.copy()
            tmp[:-1, :] |= band_mask[1:, :]
            tmp[1:, :] |= band_mask[:-1, :]
            tmp[:, :-1] |= band_mask[:, 1:]
            tmp[:, 1:] |= band_mask[:, :-1]
            band_mask = tmp
        band_ys, band_xs = np.where(band_mask)
        n_band = int(len(band_ys))
        if n_band == 0:
            return canvas
        getattr(log, "debug", log)(f"  band pixels: {n_band} ({100*n_band/band_mask.size:.2f}% of canvas)")
        # Sparse accumulators -- 1 entry per band pixel, not per canvas pixel.
        accum = np.zeros((n_band, 3), dtype=np.float32)
        wsum = np.zeros(n_band, dtype=np.float32)
        # Index from (y, x) -> position in sparse array via flat lookup.
        flat_idx = np.full(band_mask.shape, -1, dtype=np.int64)
        flat_idx[band_ys, band_xs] = np.arange(n_band)
        bar = ProgressBar(len(items), prefix="feather")
        for fname, x, y, path, s in items:
            tw = max(1, int(round(tw_base * s)))
            th = max(1, int(round(th_base * s)))
            x_i = max(0, int(round(x)))
            y_i = max(0, int(round(y)))
            tx0 = max(0, y_i); tx1 = min(canvas_h, y_i + th)
            ty0 = max(0, x_i); ty1 = min(canvas_w, x_i + tw)
            if tx1 <= tx0 or ty1 <= ty0:
                continue
            ax0_t = tx0 - y_i; ax1_t = tx1 - y_i
            ay0_t = ty0 - x_i; ay1_t = ty1 - x_i
            # Reuse the tile decoded in the winner pass (already resized
            # with flat-field + gains applied); skip the redundant
            # JPEG decode + LANCZOS resize.
            arr_full = tile_arr_cache.get(fname)
            if arr_full is None:
                continue
            tile_sub = arr_full[ax0_t:ax1_t, ay0_t:ay1_t].astype(np.float32)
            # Pyramid weight cropped to same region
            key = (th, tw)
            if key not in weight_cache:
                yy = np.minimum(np.arange(th), np.arange(th)[::-1]).astype(np.float32) + 1.0
                xx = np.minimum(np.arange(tw), np.arange(tw)[::-1]).astype(np.float32) + 1.0
                weight_cache[key] = np.minimum(yy[:, None], xx[None, :])
            tile_sub_w = weight_cache[key][ax0_t:ax1_t, ay0_t:ay1_t]
            # Pick out band pixels within this tile's region.
            sub_band = band_mask[tx0:tx1, ty0:ty1]
            sub_idx = flat_idx[tx0:tx1, ty0:ty1]
            local_ys, local_xs = np.where(sub_band)
            if len(local_ys) == 0:
                continue
            sparse_targets = sub_idx[local_ys, local_xs]
            tile_pixels = tile_sub[local_ys, local_xs]   # (n, 3)
            tile_weights = tile_sub_w[local_ys, local_xs]  # (n,)
            # Accumulate. np.add.at does indexed-accumulate (handles
            # repeats — there can't be repeats here, since each (y, x)
            # maps to one sparse index, but the API is correct).
            np.add.at(accum, sparse_targets, tile_pixels * tile_weights[:, None])
            np.add.at(wsum, sparse_targets, tile_weights)
            bar.update()
        bar.close()
        # Normalise where covered.
        covered = wsum > 0
        blended = np.zeros_like(accum)
        np.divide(accum, wsum[:, None], out=blended, where=covered[:, None])
        # Write back into canvas at band positions.
        out_pixels = np.clip(blended, 0, 255).astype(np.uint8)
        canvas[band_ys[covered], band_xs[covered]] = out_pixels[covered]

    if seam_sigma > 0:
        getattr(log, "debug", log)(f"  seam pixels: {boundary_count} ({100*boundary_count/b.size:.4f}% of canvas)")
        if boundary_count > 0:
            # Dilate boundary to cover the smoothing radius (~3*sigma).
            r = max(1, int(np.ceil(seam_sigma * 3)))
            dilated = b.copy()
            for _ in range(r):
                tmp = dilated.copy()
                tmp[:-1, :] |= dilated[1:, :]
                tmp[1:, :] |= dilated[:-1, :]
                tmp[:, :-1] |= dilated[:, 1:]
                tmp[:, 1:] |= dilated[:, :-1]
                dilated = tmp
            # Restrict the heavy gaussian to the dilated boundary's bounding box
            # so we don't filter the entire canvas.
            ys, xs = np.where(dilated)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            sub = canvas[y0:y1, x0:x1].astype(np.float32)
            blurred = gaussian_filter(sub, sigma=(seam_sigma, seam_sigma, 0))
            sub_mask = dilated[y0:y1, x0:x1]
            sub[sub_mask] = blurred[sub_mask]
            canvas[y0:y1, x0:x1] = sub.clip(0, 255).astype(np.uint8)

    return canvas


def build_canvas(folder: Path, coords: dict, downsample: int, blend: bool, feather_power: float, flat_field: np.ndarray | None = None, tile_gains: dict | None = None, tile_scales: dict | None = None, log=print) -> np.ndarray:
    items = []
    for fname, (x, y) in coords.items():
        path = folder / fname
        if not path.exists():
            log(f"  WARN: missing tile {fname}")
            continue
        s = (tile_scales or {}).get(fname, 1.0)
        items.append((fname, x / downsample, y / downsample, path, s))
    if not items:
        raise RuntimeError(f"No tiles found for {folder}")

    with Image.open(items[0][3]) as im:
        tw_full, th_full = im.size
    tw_base, th_base = tw_full // downsample, th_full // downsample

    min_x = min(it[1] for it in items)
    min_y = min(it[2] for it in items)
    items = [(n, x - min_x, y - min_y, p, s) for n, x, y, p, s in items]

    canvas_w = int(np.ceil(max(it[1] + tw_base * it[4] for it in items)))
    canvas_h = int(np.ceil(max(it[2] + th_base * it[4] for it in items)))
    log(f"      canvas {canvas_w} × {canvas_h} px ({len(items)} tiles)")
    getattr(log, "debug", log)(
        f"  canvas detail: tile {tw_base}x{th_base}, downsample={downsample}, "
        f"blend={'on (P=' + str(feather_power) + ')' if blend else 'off'}"
    )

    items.sort(key=lambda it: (it[2], it[1]))

    from concurrent.futures import ThreadPoolExecutor as _TPE

    def _decode_tile_uint8(item):
        fname, x, y, path, s = item
        tw = max(1, int(round(tw_base * s)))
        th = max(1, int(round(th_base * s)))
        with Image.open(path) as im:
            im = im.convert("RGB")
            if (tw, th) != (tw_full, th_full):
                im = im.resize((tw, th), LANCZOS)
            arr = np.asarray(im)
        return fname, x, y, tw, th, arr

    def _decode_tile_float32(item):
        fname, x, y, path, s = item
        tw = max(1, int(round(tw_base * s)))
        th = max(1, int(round(th_base * s)))
        with Image.open(path) as im:
            im = im.convert("RGB")
            if (tw, th) != (tw_full, th_full):
                im = im.resize((tw, th), LANCZOS)
            arr = np.asarray(im, dtype=np.float32)
        if flat_field is not None and arr.shape[:2] == flat_field.shape[:2]:
            arr = arr * flat_field
        if tile_gains is not None and fname in tile_gains:
            aff = tile_gains[fname]
            arr = arr * aff[:3] + aff[3:]
        return fname, x, y, tw, th, arr

    if not blend:
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        bar = ProgressBar(len(items), prefix="paint")
        try:
            with _TPE(max_workers=min(8, len(items))) as _ex:
                for fname, x, y, tw, th, arr in _ex.map(_decode_tile_uint8, items):
                    x_i = max(0, int(round(x)))
                    y_i = max(0, int(round(y)))
                    x2 = min(x_i + tw, canvas_w)
                    y2 = min(y_i + th, canvas_h)
                    canvas[y_i:y2, x_i:x2] = arr[: y2 - y_i, : x2 - x_i]
                    bar.update()
        finally:
            bar.close()
        return canvas

    accum_gb = canvas_h * canvas_w * 3 * 4 / 1e9
    wsum_gb = canvas_h * canvas_w * 4 / 1e9
    getattr(log, "debug", log)(f"  blending buffers: accum {accum_gb:.1f} GB + wsum {wsum_gb:.1f} GB")

    accum = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    wsum = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    weight_cache: dict[tuple[int, int], np.ndarray] = {}

    _ex = _TPE(max_workers=min(8, len(items)))
    futures = [_ex.submit(_decode_tile_float32, it) for it in items]

    bar = ProgressBar(len(futures), prefix="blend")
    try:
        for fut in futures:
            fname, x, y, tw, th, arr = fut.result()
            key = (th, tw)
            if key not in weight_cache:
                weight_cache[key] = _pyramid_weight(th, tw, feather_power)
            weight_full = weight_cache[key]
            x_i = max(0, int(round(x)))
            y_i = max(0, int(round(y)))
            x2 = min(x_i + tw, canvas_w)
            y2 = min(y_i + th, canvas_h)
            sub_arr = arr[: y2 - y_i, : x2 - x_i]
            sub_w = weight_full[: y2 - y_i, : x2 - x_i]
            accum[y_i:y2, x_i:x2] += sub_arr * sub_w[..., None]
            wsum[y_i:y2, x_i:x2] += sub_w
            bar.update()
    finally:
        bar.close()
        _ex.shutdown()

    # Divide only where a tile actually contributed; uncovered pixels stay
    # zero. Do NOT clamp wsum to a global floor: pyramid weights at tile
    # edges can be far below 1e-6, and clamping the divisor would collapse
    # those edge pixels to ~0 (visible black frames on tiles whose corners
    # have no overlapping neighbour).
    canvas_f = np.zeros_like(accum)
    covered = wsum > 0
    np.divide(accum, wsum[..., None], out=canvas_f, where=covered[..., None])
    canvas = canvas_f.clip(0, 255).astype(np.uint8)
    return canvas


def _atomic_replace(tmp_path: Path, out_path: Path) -> None:
    """Move tmp -> out_path atomically (same filesystem). Pathlib's
    replace() maps to os.replace which is atomic on POSIX and Windows.
    Used by save_full / save_preview so a Ctrl+C mid-write can never
    leave a partial file at the final path that --override-previous
    would later mistake for a finished run."""
    tmp_path.replace(out_path)


def save_full(canvas: np.ndarray, out_path: Path, log) -> int:
    img = Image.fromarray(canvas, mode="RGB")
    use_bigtiff = canvas.nbytes > 3_500_000_000  # 4 GB TIFF limit
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        try:
            img.save(
                tmp_path, format="TIFF", compression="tiff_deflate", bigtiff=use_bigtiff
            )
        except Exception as e:
            log(f"  tiff_deflate failed ({e}); retrying tiff_lzw")
            img.save(
                tmp_path, format="TIFF", compression="tiff_lzw", bigtiff=use_bigtiff
            )
        _atomic_replace(tmp_path, out_path)
    except BaseException:
        # Includes KeyboardInterrupt: tidy up the partial tmp file so
        # subsequent runs aren't confused by stray .tmp leftovers.
        if tmp_path.exists():
            try: tmp_path.unlink()
            except OSError: pass
        raise
    sz = out_path.stat().st_size
    log(f"      wrote {out_path.name} ({sz / 1e6:.1f} MB)")
    getattr(log, "debug", log)(
        f"  wrote {out_path.name}  "
        f"{canvas.shape[1]}x{canvas.shape[0]}  {sz / 1e6:.1f} MB  "
        f"(bigtiff={use_bigtiff})"
    )
    return sz


def save_preview(canvas: np.ndarray, out_path: Path, target: int, log) -> int:
    h, w = canvas.shape[:2]
    long_side = max(h, w)
    side = min(long_side, 4096)
    last_buf: io.BytesIO = io.BytesIO()
    last_dims: tuple[int, int] = (w, h)
    last_q: int = 0

    for _ in range(8):
        scale = side / long_side
        if scale < 1.0:
            new_h = max(1, int(h * scale))
            new_w = max(1, int(w * scale))
            small = np.asarray(
                Image.fromarray(canvas).resize((new_w, new_h), LANCZOS)
            )
        else:
            small = canvas
        for q in (90, 82, 75, 68, 60, 50, 40, 35):
            buf = io.BytesIO()
            Image.fromarray(small).save(
                buf, format="JPEG", quality=q, optimize=True, progressive=True
            )
            last_buf = buf
            last_dims = (small.shape[1], small.shape[0])
            last_q = q
            if buf.tell() <= target:
                _write_atomic_bytes(out_path, buf.getvalue())
                log(f"      wrote {out_path.name} ({buf.tell() / 1e6:.2f} MB)")
                getattr(log, "debug", log)(
                    f"  preview detail: {small.shape[1]}x{small.shape[0]} q={q}"
                )
                return buf.tell()
        side = max(800, int(side * 0.75))

    _write_atomic_bytes(out_path, last_buf.getvalue())
    sz = last_buf.tell()
    log(
        f"  WARN: preview {out_path.name} fell back to "
        f"{last_dims[0]}x{last_dims[1]} q={last_q} {sz / 1e6:.2f} MB (> target)"
    )
    return sz


def _write_atomic_bytes(out_path: Path, data: bytes) -> None:
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        tmp_path.write_bytes(data)
        _atomic_replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            try: tmp_path.unlink()
            except OSError: pass
        raise


def verify(out_path: Path, log) -> bool:
    """Re-open the file we just wrote; confirm decode succeeds."""
    try:
        with Image.open(out_path) as im:
            im.verify()
        return True
    except Exception as e:
        log(f"  VERIFY FAILED: {out_path.name}: {e}")
        return False
