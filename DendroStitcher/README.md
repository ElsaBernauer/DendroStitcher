# dendrostitcher — microscopy tile stitcher

Stitches grids of overlapping JPEG microscope tiles (e.g. wood specimens captured by a GigaMacro stage) into single panorama images, and gives you per-seam QA metrics so you can verify the result objectively.

## Layout

| Path | Contents |
| --- | --- |
| `src/` | Python source: `stitch.py`, `seam_qa.py`, `find_blur.py`, plus the modules `match.py` / `canvas.py` / `balance.py` |
| `data/` | Specimen folders, each holding `col_XXXX_row_XXXX_zstacked.jpg` tiles (gitignored) |
| `_stitched/` | Stitcher outputs (gitignored) |
| `pyproject.toml` | Dependencies + console-script entry points |

## Quick start

If you've never used `uv` or Python, follow [INSTALL_GUIDE.md](./INSTALL_GUIDE.md) first.

After `uv sync`:

```bash
# Stitch everything in ./data/
uv run stitch

# Stitch a specific specimen (bare folder name resolves against ./data/)
uv run stitch "CMN 202.01 A"

# Fast smoke check at 1/4 resolution
uv run stitch --test "CMN 202.01 A"

# QA the result — produces <folder>_seams.txt + _seams_overlay.jpg
uv run seam_qa _stitched/*_preview.jpg
```

`uv run python -m stitch …` and `uv run python src/stitch.py …` work too — same code, just three invocation styles.

## Per-folder outputs

For each `data/<FOLDER>` stitched, three files land in `_stitched/`:

| File | Purpose |
| --- | --- |
| `<FOLDER>_full.tif` | Lossless full-resolution panorama (deflate, BigTIFF if > ~3.5 GB) |
| `<FOLDER>_preview.jpg` | JPEG ≤ 8 MB for visual inspection |
| `<FOLDER>_coords.json` | Per-tile positions, scales, and per-pair detected offsets — consumed by `seam_qa` |

A combined `_log.txt` is also saved to `_stitched/`.

## Common stitch flags

`uv run stitch --help` lists the canonical defaults; the table below summarises the most-used.

### IO & layout

| Flag | Default | What it does |
| --- | --- | --- |
| `--data-root DIR` | `data` | Folder holding specimen subfolders |
| `--out DIR` | `_stitched` | Output directory |
| `--tag STR` | `""` | Tag inserted into output filenames (`<folder>_<tag>_full.tif`); lets parameter-variant runs coexist. seam_qa picks up the tag automatically |
| `--override-previous` | off | Re-run a folder even if its outputs already exist (default skips) |
| `--test` | off | 4× downsampled run; outputs suffixed `.test`, originals untouched |
| `--verbose` / `-v` | off | Print debug detail (per-iter residuals, dropped-pair lists, timing) |
| `--fast` | off | Lower ECC iteration cap and skip phase-corr consensus when ORB confidence is high |

### Solver tuning (global lstsq)

| Flag | Default | What it does |
| --- | --- | --- |
| `--ncc-min FLOAT` | `0.30` | Minimum per-pair quality (ORB inlier-fraction / NCC peak / macro confidence) for admission to the global solve. Lower (`0.20`) on sparse-content data; higher (`0.40`) rejects more borderline pairs |
| `--init-anchor FLOAT` | `0.02` | L2 weight pulling each tile toward its auto-grid init position. Higher = tighter to grid; lower = follow per-pair measurements more freely |
| `--grid-consistency FLOAT` | `0.1` | Soft constraint that tiles in the same row share y0 and tiles in the same column share x0 (filename-derived `col_NNNN_row_MMMM`). Higher = stricter; `0` disables. Bump to `0.3+` on rigid stages where cross-axis drift is suspected to be all noise |
| `--cross-axis-weight FLOAT` | `1.0` | Per-pair cross-axis constraint weight. Reduce (e.g. `0.3`) for specimens with strong per-column/per-row stage drift |
| `--final-refine` | off | EXPERIMENTAL. After the main lstsq, re-measure each surviving pair via FFT phase-correlation on the canvas-positioned tiles and re-solve with translation-only constraints. Helps sub-pixel residuals on sparse-content data |

### Compositing & colour

| Flag | Default | What it does |
| --- | --- | --- |
| `--mode {winner,feather,hard}` | `winner` | Compositor (see [TECHNICAL_NOTE.md](./TECHNICAL_NOTE.md)) |
| `--feather-band INT` | `16` | Pixels of pyramid-weighted blend around seams in winner mode. `0` = pixel-exact |
| `--feather-power FLOAT` | `16.0` | (feather mode only) blend exponent |
| `--seam-sigma FLOAT` | `0.0` | (winner mode) gaussian smoothing at seam pixels |
| `--no-tile-match` | (gain match ON) | Disable per-tile RGB gain |
| `--gain-clamp LOW HIGH` | `0.85 1.18` | Per-channel clamp on solved tile gains |
| `--flat-field` | off | Enable radial vignette correction |

### Layout overrides

| Flag | Default | What it does |
| --- | --- | --- |
| `--no-auto-grid` | (auto-grid ON) | Use Fiji's `TileConfiguration*.txt` instead of detecting from filenames |
| `--nominal` | off | Force the uniform `TileConfiguration.txt` grid (skip the Fiji-registered variant even when present) |
| `--no-refine` | (refine ON) | Disable per-pair registration |
| `--overlap-x INT` / `--overlap-y INT` | auto | Manual overlap in full-res px (auto-grid only) |

For full algorithm details and tuning constants, see [TECHNICAL_NOTE.md](./TECHNICAL_NOTE.md).

## QA: `seam_qa`

Measures three independent signals at every adjacent-tile seam:

- **Misalignment** — cross-correlation shift between the two source tiles' overlap regions. Non-zero means registration error.
- **Hue/luma jump** — RGB mean difference between the seam's two sides. Two flavours: tile-interior (60-px-wide flanking bands) and seam-line (±4 px around the seam itself, sensitive to feather quality).
- **Sharpness jump** — Laplacian-variance ratio between sides. Non-1 means one tile is markedly blurrier.

```bash
uv run seam_qa _stitched/*_preview.jpg
```

Writes `<folder>_seams.txt` (ranked report) and `<folder>_seams_overlay.jpg` (red = misalignment, green = hue jump, blue = sharpness jump).

## Other tools

- `find_blur` — flags local blur patches in any image (`uv run find_blur _stitched/<folder>_full.tif`). See `--help`.

## Files in this repo

| File | Purpose |
| --- | --- |
| `src/stitch.py` | Main stitcher entry |
| `src/match.py` | Pair-matching helpers (ORB, phase corr, edge corr, NCC) |
| `src/canvas.py` | Canvas builders + TIFF/JPEG IO |
| `src/balance.py` | Flat-field + per-tile gain |
| `src/seam_qa.py` | 3-signal seam QA scanner |
| `src/find_blur.py` | Blur heatmap diagnostic |
| `pyproject.toml`, `uv.lock` | uv-managed dependency declaration |
| `INSTALL_GUIDE.md` | Step-by-step install for non-developers |
| `TECHNICAL_NOTE.md` | Algorithm details and design rationale |
