# Technical Note

How `stitch.py` actually works, and why each piece is the way it is. Source-of-truth: code in `src/`. If something here disagrees with the code, the code wins.

## Pipeline overview

```
data/<FOLDER>/col_XXXX_row_XXXX_zstacked.jpg
                              ↓
            filenames + NCC overlap detect    (--auto-grid, default)
                              ↓ initial grid
        per-pair refinement (parallel, up to 8 threads)
            • cell-period detection (FFT on a centre tile, 10–200 px range)
            • low-content tile detection (uniform bright field → pinned)
            • macro pre-pass: DoG bandpass + FFT phase corr per pair
              (provides ORB seed for periodic-texture pairs)
            • macro sanity check: reject lock if |Δseed| > 0.7 × cell_period
            • ORB + sub-pixel ECC on a thumbnail (chalk-only mask),
              tightened search to ±0.7 × cell_period when macro is confident
            • NCC fallback if ORB q < ncc_min, with sanity check on the result
            • Multi-peak FFT phase correlation (full-res, downsample=2),
              residual bound min(100, 0.6 × cell_period) when known
            • Edge-map phase correlation (3rd vote)
            • Subdivided NCC patches (per-pair scale signal)
            • 3-way consensus: keep the answer 2 of 3 algorithms agree on
              within 5 px, fall back to ORB-only if none agree
                              ↓
            off-by-cell-period outlier filter (improvement 1)
            • drop pairs whose dominant-axis offset deviates ≈ N × cell_period
              from the row/col group median (off-by-cell signature)
            • drop pairs whose deviation > 1.5 × cell_period (gross outlier)
                              ↓
            global least-squares solve
            • per-tile (tx, ty, scale) — 3 unknowns each
            • L2 reg toward initial coords (--init-anchor, default 0.02)
            • L2 reg toward scale 1.0 (REG_S = 1.0)
            • soft row-Y / col-X consistency (--grid-consistency, default 0.1)
            • iterative pair outlier rejection (adaptive cap; cell-period
              multiples among above-threshold residuals are dropped, others
              kept as lstsq-compromise to break the cascade-failure mode)
            • per-tile scale clamp [0.98, 1.02]
                              ↓
                  optional --final-refine (FFT snap on canvas, confidence-gated)
                              ↓
                  optional flat-field correction (--flat-field)
                              ↓
                  per-tile RGB gain matching (default ON)
                              ↓
                  compositing (--mode {winner, feather, hard})
                  • winner default: pyramid-weight argmax (Voronoi)
                  • optional --feather-band N: sparse pyramid-weighted
                    blend within ±N px of every seam (default 16)
                              ↓
              TIFF (lossless) + JPEG preview (≤ 8 MB) + coords.json
```

## 1. Coordinate loading

`auto_grid_coords` (default; `--auto-grid` is on by default) builds the grid from filenames + NCC-based overlap detection. `--no-auto-grid` falls back to:

- `TileConfiguration.registered.txt` (Fiji per-tile refined positions, preferred), or
- `TileConfiguration.txt` (nominal stage grid, last resort).

The nominal grid's step is in stage units, not imaged-pixel pitch — only useful as a starting point.

## 2. Per-pair refinement (`refine_per_tile_positions` in `stitch.py`)

For every 4-connected pair (selected by `is_adjacent` with a 1.2× tile-dim cross-axis bound, so low-overlap data isn't silently rejected):

### 2a. Cell-period detection
- A 1-D FFT on the central tile's mid-strip identifies the dominant wood-cell ring period (range 10–200 px at full-res). The detected `cell_period_hint` bounds the macro sanity check, the off-by-cell-period outlier filter, the iterative residual rejection's drop signature, and the phase-corr peak-search residual.
- Falls back to legacy bounds when undetected (mostly-empty specimens, very smooth textures).

### 2b. Low-content tile detection
- Tiles with `std() < 5` AND `chalk-mask fraction < 0.5 %` are flagged as "uniform bright field" — there is no ORB-matchable content in their overlap.
- Their pairs are skipped from per-pair matching; position is determined by `--init-anchor` + `--grid-consistency`.
- They are also excluded from the row/col `--grid-consistency` chains, so their grid pin doesn't propagate to their content-rich neighbours.

### 2c. Macro pre-pass (`_macro_seed_offset`)
- DoG bandpass per tile (σ_lo ≈ 0.6 × cell_period, σ_hi ≈ 4 × cell_period) attenuates both the cell-frequency band and the DC/illumination gradient, leaving only macro features (bark edge, heartwood/sapwood transition, disc outline). The non-periodic bandpass output produces a single dominant FFT phase-corr peak.
- Output is sanity-checked: rejected when `|macro - nominal_step| > 0.7 × cell_period` in either axis.
- Surviving macro lock with confidence > 0.3 replaces the ORB seed AND tightens the ORB search radius to ±0.7 × cell_period (off-by-cell-period guard).
- Confidence in (0.1, 0.3] uses macro as ORB seed but keeps the wide search radius (sparse-content data needs it).
- Below 0.1 the macro is kept only as an ORB-failure fallback inside `_process_pair`.

### 2d. ORB + thumbnail ECC (`_orb_refine_pair_offset` in `match.py`)
- Tiles downsampled to `THUMB_LONG = 1500` px on the long axis.
- ORB descriptors over a chalk-only mask (pixels < 200), brute-force Hamming-matched, sub-pixel via `cv2.cornerSubPix`.
- Median of inliers gives the coarse offset; one ECC translation refinement narrows further.
- If the resulting `q < --ncc-min`, falls back to a coarse-then-fine NCC search (`_refine_pair_offset`). The NCC fallback's result is sanity-checked against the seed (drop if `|NCC - seed| > 0.7 × cell_period`) so spurious peaks on mostly-empty overlaps can't enter the lstsq.
- If both fail, the macro lock (when available) becomes the pair offset with confidence-derived `q`.

### 2e. Multi-peak phase correlation (`_phase_corr_correction`)
- Operates on full-res tiles (cached in a shared dict — each tile read off disk only once per pass, reused across the 2–4 pairs touching it).
- Overlap region downsampled by 2 before the FFT (4× faster).
- Computes the full cross-correlation surface, finds local-max peaks, picks the peak closest to the ORB-validated seed within a residual bound `min(100, 0.6 × cell_period)` (when cell_period is detected) among peaks at ≥ 95 % of the global maximum. Why: on uniform wood texture the CC surface has many near-equal peaks at the cell-ring period; the global max isn't unambiguously correct. The cell-period-tightened bound makes off-by-one-cell peaks structurally unreachable.
- Sub-pixel via parabolic fit on the chosen peak's neighbourhood.

### 2f. Edge-map phase correlation (`_edge_phase_corr_correction`)
- Canny edges of the same overlap → phase correlate → 3rd independent vote. Edge maps are blur-tolerant: a sharp edge in A and a slightly-blurry one in B both produce a thin edge segment at roughly the same place.

### 2g. 3-way consensus
- The three estimates (ORB seed, multi-peak phase corr, edge phase corr) are clustered within a 5-px agreement radius (`AGREE = 5.0`).
- The largest cluster wins — its median (dx, dy) is the per-pair offset. If no cluster of ≥ 2 forms, falls back to ORB-only.

### 2h. Patch measurements (`_measure_pair_patches`)
- The overlap is subdivided into 4 strips along its long axis; each strip's local translation is NCC-refined.
- Search radius is wide (±32 thumbnail-px) so scale-induced edge-of-overlap shifts (~10 px for 1 % scale on a 2000-px overlap) don't drop out.
- These per-patch correspondences give the global solver the spatial structure it needs to fit per-tile scale.

### 2i. Off-by-cell-period outlier filter (improvement 1)
- Pairs are grouped by row (column-step measurements) and by column (row-step measurements). The median dominant-axis offset within each group is robust to a few outliers (requires ≥ 3 pairs per group).
- A pair is dropped iff the deviation from its group median **either** lies within ±20 % of an integer cell-period multiple (`N × cell_period`, N ≥ 1 — the off-by-cell-period signature: ORB locked onto a wrong inlier cluster shifted by exactly one or more cell-periods) **or** exceeds 1.5 × cell_period (gross outlier).
- Genuine oblique drift (chalk lines, wood splits) has arbitrary deviation < 0.5 × cell_period in the dominant axis (column-step is unchanged by oblique features), so it is preserved.

## 3. Per-tile sharpness weighting

Laplacian variance over each tile's chalk-mask region → normalised across the tile set into a `[0.25, 1.0]` weight via 10/90-percentile clipping. Each pair-and-patch row in the global system is multiplied by `min(w_a, w_b)`. Effect: blurry tiles (out-of-focus pith, blank tiles) contribute less, so sharp neighbours drive their alignment.

## 4. Global least-squares solve

Per-tile unknowns: `(tx_i, ty_i, s_i)` — translation + uniform scale.

**Constraints:**
- Per-pair translation: `tx_b − tx_a = dx_pair`, `ty_b − ty_a = dy_pair`. Cross-axis weight scaled by `--cross-axis-weight` (default 1.0); reduce on stages with strong per-column/row drift to stop noisy cross-axis offsets dragging tiles.
- Per-patch (one per axis, two equations per patch):
  ```
  s_a · xa + tx_a − s_b · xb − tx_b = 0
  s_a · ya + ty_a − s_b · yb − ty_b = 0
  ```
- Soft row-Y / col-X consistency (filename-derived `col_NNNN_row_MMMM`): for each row, all tiles share `y0`; for each column, all tiles share `x0`. Implemented as an N−1-length chain of soft constraints per row/col at weight `GRID_W = --grid-consistency` (default 0.1). Low-content tiles are excluded from the chain so their grid pin can't propagate.

**Regularisation:**
- `REG_W = --init-anchor` (default 0.02) toward initial coords. ~50-px tile drift is essentially free; beyond that a quadratic penalty pulls back. Lower (0.005) on high-drift stages, higher to pin closer to the nominal step.
- `REG_S = 1.0` toward `s = 1` (small relative to patch coefficients ~6000, but enough to nudge unconstrained tiles).
- Tile 0 pinned with `PIN_W = 100`. Canvas is later re-anchored to the leftmost/topmost tile so the absolute pin is irrelevant.

**Pair-weight ambiguity factor:** each pair's lstsq weight is multiplied by `_amb_factor` derived from the standard phase-corr top1/top2 peak ratio. Pairs whose CC surface had two near-equal peaks (off-by-cell-period candidates) get clipped to a 0.1× floor so neighbour pairs with cleaner peaks dominate the column/row layout.

**Iterative outlier rejection** (up to 4 iterations):
- Threshold `t = max(15, min(cap, 3 × median_residual))` with **adaptive cap**: 60 px when the solve is well-converged (`med ≤ 30`), 200 px when it is struggling on sparse-content data (CMB 213.01 starts iter 1 at median ~140 px; the legacy 60-px cap would drop the bulk of legitimate measurements and leave the canvas torn).
- Pairs above threshold are dropped **only** if their residual is approximately an integer multiple of `cell_period` (the off-by-cell-period signature). Above-threshold residuals that are *not* cell-period multiples are kept — they signal lstsq compromise, not pair fault, and dropping them triggers a cascade where the next iteration drops still-good pairs.

**Per-tile scale clamp:** each `s_i` clipped to `[0.98, 1.02]` after the final solve. Larger values are the lstsq diverging on bad patch matches — clamp the runaway tile rather than rejecting the whole batch.

## 4b. Optional final refine (`--final-refine`, off by default)

After the main lstsq, each surviving pair gets one more pass of FFT phase-correlation on its overlap rectangle, **seeded from the canvas-positioned tiles** instead of the original thumbnails. The refined offset feeds a minimal lstsq with only per-pair translation rows + a 2-D pin + a tiny per-tile L2 anchor (`FR_REG_W = 0.05 × init_anchor`) — no grid consistency, no scale rows.

The snap is gated two ways:
- Maximum correction bounded by `max(30, 0.6 × cell_period)` so the FFT can't lock onto a cell-period-shifted peak.
- Confidence-gated (`peak_conf ≥ 0.3`) so pairs whose overlap is asymmetric content (wood disc edge meeting background) keep their lstsq position untouched — those overlaps produce noise-dominated FFT peaks that would otherwise drag the tile.

## 5. Optional flat-field correction (`--flat-field`)

`estimate_flat_field` in `balance.py`. Off by default. Fits a smooth radial polynomial `I(r) = a + b·r² + c·r⁴` to the median-across-tiles luminance. Radial fit avoids leaking specimen structure into the correction (which an unsmoothed median would, producing tile-aligned bands).

## 6. Per-tile RGB gain matching (default ON, `--no-tile-match` to disable)

`estimate_tile_gains` in `balance.py`. Solves a least-squares system over every overlapping pair in mean-preserving form:
```
corrected = mu_global + (raw - mu_global) × gain_i
```
3 channels solved independently. Gains clipped to `[0.85, 1.18]`. The mean-preserving form keeps saturated content (chalk lines, reflections) at white across tiles, instead of greying it.

## 7. Compositing (`canvas.py`)

Three modes via `--mode`:

- **`winner` (default).** Each canvas pixel comes from the tile whose centre is closest to it (Voronoi by linear pyramid weight argmax). No averaging — tile interiors stay at pristine source resolution.
  - With `--feather-band N` (default 16), pixels within N px of any tile boundary are re-rendered by pyramid-weighted average of all tiles covering them. Edge-of-tile contributions weight less than centre-of-tile, automatically suppressing vignetted boundaries. Implementation uses sparse 1D buffers indexed by band-pixel list (stays small even when band's bbox spans the whole canvas).
  - With `--seam-sigma S > 0`, an additional gaussian blur is applied at boundary pixels (default 0, disabled).
- **`feather`.** Whole-overlap pyramid-weighted average via `--feather-power` (default 16, sharper centres + thinner blend band as the power increases). Roughly 2× the memory of `winner`.
- **`hard`.** Diagnostic only — last-painted-wins paste, exposes raw registration error.

## 8. Save + verify

`save_full` writes a deflate-compressed TIFF (BigTIFF when above the 4 GB classic-TIFF limit). `save_preview` iteratively reduces dimensions and JPEG quality until the file fits the 8 MB target. `verify` reopens both files and confirms decodability.

`stitch_folder` also writes `<FOLDER>_coords.json` with:
- per-tile `(x, y, scale)` in canvas coords,
- the canvas `anchor` offset that's been applied,
- a `pairs` list of per-pair detected `(dx, dy, q)` offsets — surfaces what each pair's matcher claimed before the global lstsq potentially compromised it.

## QA: `seam_qa.py`

Reads the canvas + `coords.json` (so it knows exactly where each seam sits) and measures three independent signals at every adjacent-tile seam:

- **Misalignment** — loads both source tiles, cross-correlates their actual overlap region within a 5%-of-overlap-dim search bound. The peak's distance from (0, 0) is the registration error in full-res pixels.
- **Tile-interior hue jump** — mean-RGB difference between two 60-px-wide flanking bands. Captures per-tile colour drift (lighting, vignetting, auto-WB). Unaffected by feather-band blending.
- **Seam-line hue jump** — mean-RGB difference within ±4 px of the seam itself. Inside the feather band — drops as `--feather-band` increases when there's a real colour gap.
- **Sharpness jump** — Laplacian-variance ratio between the two flanking bands. Non-1 means one tile is markedly blurrier.

Outputs:
- `<FOLDER>_seams.txt` — ranked text report (one section per metric)
- `<FOLDER>_seams_overlay.jpg` — canvas with bad seams marked: red = misalignment, green = hue jump, blue = sharpness jump

## Performance

- Per-pair refinement uses `ThreadPoolExecutor` (up to 8 workers). `cv2.findTransformECC`, `cv2.matchTemplate`, FFT, and PIL JPEG decode all release the GIL during compute.
- Shared full-res tile cache (`dict[fname, ndarray]`) — each tile read off disk once per refinement pass, reused across the 2–4 pairs touching it.
- Canvas building (`_build_canvas_winner`) parallelises tile decoding via the same thread pool while painting serially into the shared canvas.
- Phase correlation runs at downsample 2 with `upsample_factor=10`. Tighter precision (downsample 1, upsample 50) was tested and gave numerically identical answers — the residual user-visible misalignments come from the wood-vs-chalk peak choice, not from precision.

## Known limitations

- **Repetitive wood-cell texture creates near-equal CC peaks** (verified: top 10 peaks within 4 % of the global max on CMN row pairs). 3-way consensus + multi-peak picker reduce but don't eliminate the resulting alignment ambiguity.
- **No per-tile rotation.** The model is translation + uniform scale only. Rotation was prototyped and reverted — added instability without clear visual benefit.
- **Sharp/blurry source-tile mismatches** intrinsically limit alignment precision in those regions; the sharpness weighting reduces but doesn't eliminate the impact.
- **All-blank tiles** (e.g. an all-black col 8 in a partial-grid specimen) propagate huge per-pair residuals through the global solve. The outlier rejection catches the worst, but degenerate tiles ideally shouldn't be in the input.
