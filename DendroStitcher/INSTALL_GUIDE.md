# Install Guide

Walk through getting the stitcher running from scratch. No prior Python or command-line experience needed.

## What you'll install

1. **uv** — a fast Python package and project manager (downloads Python and the libraries we need).
2. The stitcher's dependencies (`numpy`, `pillow`, `opencv-python`, `scipy`, `scikit-image`, `pytest`, `ruff`) — `uv` handles all of these in one command.

You do **not** need to install Python yourself. `uv` does that.

## Step 1 — Open a terminal

- **Linux:** Terminal / Konsole / gnome-terminal
- **macOS:** ⌘+Space, type "Terminal", press Enter
- **Windows:** Start key, type "PowerShell", press Enter

## Step 2 — Install uv

Paste **one** of these into the terminal and press Enter.

**Linux or macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Wait until it finishes (10–30 seconds), then **close the terminal and open a new one** so the system picks up the new `uv` command.

Verify:
```bash
uv --version
```

## Step 3 — Get into the project folder

```bash
cd ~/Desktop/dendrostitcher    # or wherever you put the project
ls
```

You should see `pyproject.toml`, `src/`, `data/`, `README.md`, etc.

## Step 4 — Install the project + its dependencies

```bash
uv sync
```

The first time this runs:
- downloads a Python interpreter,
- downloads ~150 MB of library packages,
- builds the project as an editable wheel (so the `stitch` / `seam_qa` / `find_blur` console scripts become available),
- creates a `.venv/` folder.

It typically takes 1–2 minutes. Subsequent runs use the cache and finish in seconds.

If you see "Resolved … packages" + "Installed … packages" with no errors, you're done.

## Step 5 — Try it

Place specimen folders in `./data/`. Each must contain `col_XXXX_row_XXXX_zstacked.jpg` tiles.

Run the fast smoke check first:
```bash
uv run stitch --test
```

`--test` runs at 1/4 resolution; outputs land in `./_stitched/<FOLDER>_full.test.tif` and `_preview.test.jpg`. Lets you verify the pipeline works in a couple of minutes per specimen.

Once those look right:
```bash
# Full-resolution pass on everything in data/
uv run stitch

# Or just one specimen (bare folder name, no path needed)
uv run stitch "CMN 202.01 A"
```

Expect 5–15 minutes per specimen at full resolution.

After stitching, run the QA tool:
```bash
uv run seam_qa _stitched/*_preview.jpg
```

This produces a `<FOLDER>_seams.txt` report and a `<FOLDER>_seams_overlay.jpg` overlay highlighting misaligned / colour-mismatched / sharpness-mismatched seams.

## Three equivalent ways to invoke each tool

```bash
# Console-script style (after uv sync)
uv run stitch "CMN 202.01 A"

# Module form
uv run python -m stitch "CMN 202.01 A"

# Script-path form
uv run python src/stitch.py "CMN 202.01 A"
```

Same code, same result. Pick whichever feels natural.

## Troubleshooting

**"uv: command not found"** — restart the terminal. Still nothing? See https://docs.astral.sh/uv/getting-started/installation/

**"No module named 'numpy'"** — you ran `python …` directly instead of `uv run …`. The `uv run` prefix activates the project environment.

**Out of memory** — a full-res stitch can use ~10 GB RAM. Use `--test` to validate first. Avoid `--mode feather` (it doubles memory vs default `winner` + `--feather-band 16`).

**Slow run** — per-pair refinement runs across up to 8 CPU cores. Fewer cores = slower, nothing's broken.

**Output looks misaligned / has colour bands** — check `_seams_overlay.jpg`; the overlay tells you which seams are flagged for which signal. The text report ranks them.

## Updating

```bash
uv sync --upgrade   # latest deps
uv self update      # update uv itself
```
