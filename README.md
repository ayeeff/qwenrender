# qwenrender

Render **isometric.nyc-style** city visuals from the R2 `globe` PMTiles archives with the
fine-tuned **Qwen-Image-2.1** LoRA, on Modal H100, driven by GitHub Actions.

This repo was assembled from `D:\github\qwen_lora_ab` (the LoRA A/B + full fine-tune workspace).
For the same lat/lon it renders two R2 inputs and compares them side by side:

| input | R2 key | look |
|---|---|---|
| `proxyinput` | `data/<city>-2d/<city>-proxyinput.pmtiles` | flat top-down orthographic z15 basemap (512×512 WebP) |
| `whitebox` | `data/<city>-2d/<city>-whitebox.pmtiles` | axonometric iso3d whitebox built from proxyinput + Overture buildings |
| `context` (quadrant template) | `data/<city>-2d/<city>-isometric.pmtiles` | finished isometric pixel-art layer (512×512 webp, z8–z16) used as style context |

## Why the LoRA "barely rendered anything" at first

The LoRA (omni_v04, r32/1024, ckpt-435) is not a generic style-transfer adapter. In
`D:\github\isometric` the original models are **omni-infill editors**
(`docs/models.md`, `src/isometric_nyc/synthetic_data/create_omni_dataset.py`,
`src/isometric_nyc/generation/infill_template.py`, `tasks/010_omni_generation_dataset.md`):

- input = a **1024×1024 template** made of 512×512 quadrants; the region to generate is filled with
  *raw render* pixels and **always outlined by a 2px pure-red border** (255,0,0);
  the rest of the template is already-generated pixel art (when there is context);
- target = the same tile fully rendered as `<isometric nyc pixel art>`;
- mix: full tile 20 %, quadrant 18 %, half 17 %, middle strip 15 %, strips 10 %, rect infill 20 %;
- prompt: *"Fill in the outlined section with the missing pixels corresponding to the
  <isometric nyc pixel art> style, removing the border and exactly following the
  shape/style/structure of the surrounding image (if present)."* (the render→generation CSV uses
  *"Convert the input image to <isometric nyc pixel art>"*);
- the raw pixels in training are realistic isometric 3D *renders* of the tile (hundreds of
  quadrants), optionally preprocessed with the "Perfect Corruption" recipe
  (`desaturation 0.5 → noise 1.0 → gamma_shift 1.0`, `image_preprocessing.py`).

The first version of `render.py` passed a plain 1024×1024 R2 image with **no red outline and no
pixel-art context**. The LoRA therefore saw no "outlined section" to fill and treated the whole
image as finished context: it just cleaned it up (MAE vs input 10.8–11.6, saturation unchanged).
Adding the red border alone (whole-tile `template=full`) only made it remove the border and still
copy the content. The `template=quadrant` infill template below fixes the "barely changes" failure
and produces coherent isometric pixel art, but it does **not** yet reach image2's density/colour:
see "Verified result" at the end for the measured gap and the base-vs-LoRA comparison.

## Templates (`render.py --template`)

| template | 1024×1024 model input | default prompt |
|---|---|---|
| `quadrant` (default) | 2×2 block of z<zoom> tiles: three quadrants are pixel-art tiles from `newyork-isometric.pmtiles` (context), one quadrant (default bottom-right, `--quadrant 0..3` = TL,TR,BL,BR) is the **raw input tile** (native z15 tile from proxyinput/whitebox) and is outlined in red (2 px). | infill prompt |
| `full` | the stitched raw input (3×3 tiles → 1536² → 1024²) with a red border around the whole tile (training `TYPE_FULL`). | convert prompt |
| `raw` | the stitched raw input with no border at all (legacy behaviour). | convert prompt |

Optional "Perfect Corruption" on the raw region (all templates): `--desat`, `--noise`,
`--gamma-crush` (0..1, applied in that order exactly like `image_preprocessing.py`).

## Grid mode (`--grid N`, e.g. 9 = 9×9 cells, both inputs)

`--grid 9` (workflow input `grid=9`) renders an N×N block of z<zoom> tiles around the centre
tile — 81 cells (4608×4608 px) for 9×9 — for **both** proxyinput and whitebox, in place of the 15
single-tile comparison files. It uses the recipe that actually reproduces the image2 look: the
**base Qwen-Image-2.1 (no LoRA)** on the full-template convert task — a 1024×1024 raw window
outlined in red is converted with the prompt `Convert the input image to <isometric nyc pixel art>`
(the LoRA/quadrant-template infill approach of runs 3–4 barely restyled the images and is not used
for grids).

How a grid is built: the raw 9×9 block (4608², tiles fetched from R2) is covered by 1024² windows
sliding with stride 768 (overlap 256; 6×6 = 36 windows per input for 9×9). Each window is converted
at the requested `steps` and the windows are combined with a **multi-band stitch**: high
frequencies (building edges) come from exactly one window via a Voronoi core partition (no
ghosted/faint double buildings), while low frequencies (overall tone, water colour) are
feather-blended across the overlaps (Gaussian lowpass σ=24 px), so independent window generations
do not show up as rectangular tone blocks. (`--grid` earlier used a plain feather blend, which
ghosted buildings, and then a pure hard stitch, which exposed tone blocks; run 7 is the multi-band
version.) `report.json` records `seam_ratio` on the 512 px tile grid and `window_seam_ratio`
across the window cores.

**Water/park mask (`--mask-water-parks`, workflow input `mask_water_parks`, runs 9–10).** The base
convert pass invents ships, piers, bridges and buildings over water/parks (run 7: 8.3 % of raw water
pixels and 15.1 % of raw park pixels are non-water/non-green on proxyinput, 6.5 % / 12.7 % on
whitebox). With `--mask-water-parks`, after each window convert the water and park/forest pixels
(mask from the raw window: water hue 188–225°, sat ≥ 0.45; park hue 65–160°, sat ≥ 0.28) are
restored from the raw window before the multi-band stitch. Experiments on the same 9×9 block:

| run | change | proxy water inv / park inv | whitebox water inv / park inv | water IoU / park IoU (px, wb) |
|---|---|---|---|---|
| 8 | stricter prompt only | 4.6 % / 13.8 % | 6.1 % / 15.7 % | 0.624 / 0.321 |
| 9 | mask, base prompt | 0.2 % / 0.2 % | 0.1 % / 0.2 % | 0.771 / 0.547 |
| 10 | stricter prompt + mask | 0.2 % / 0.3 % | 0.1 % / 0.4 % | 0.670 / 0.391 |

(run 7 baseline: water inv 8.3 % / 6.5 %, park inv 15.1 % / 12.7 %, water IoU 0.735 / 0.721, park
IoU 0.508 / 0.479.) The stricter prompt (run 8) is not a reliable fix: it lowers proxyinput water
invasion but erases real bridges, shifts shorelines/parks (IoU down), cuts fine detail (edge
fraction 0.232 → 0.180 on whitebox) and makes whitebox park invasion slightly worse. Masking
alone (run 9) is the best of the three: invasion ≈ 0 on both inputs and layout fidelity (IoU) is
higher than the baseline, while land pixels stay identical to run 7. Trade-off: masked water/parks
revert to the raw look (proxyinput: flat blue with raw bridge/route lines; whitebox: flat blue with
the raw tile-seam bands) instead of the model's pixel-art water/boats/trees. Strict prompt + mask
(run 10) adds nothing because the mask already zeroes invasion, and the prompt's layout drift
remains (bridges disappear, water IoU 0.670 / 0.716).

Outputs (R2 + volume; also returned to `out/<run_id>/` and the artifact):
`<kind>__grid9x9.png` (rendered 4608×4608 full res), `<kind>__grid9x9_raw.png` (the original
source: raw z15 tiles stitched 9×9, 4608×4608, byte-for-byte the model input before windowing),
`<kind>__grid9x9_overview.png` (render, 1024²), `<kind>__grid9x9_raw_overview.png` (source,
1024²), `grid9x9_compare.png` (2×2 contact sheet: original source vs render, both inputs) and
`report.json` (`model`, `grid_windows`, `grid_cells[kind]`: `windows`, `time_s`,
`seam_boundary_diff`, `interior_adjacent_diff`, `seam_ratio`, `window_seam_ratio`, `red_frac`,
`raw_png`, `raw_png_bytes`).

Timing on one H100: base convert at 14 steps ≈ 3 s per 1024² window; a 9×9 grid (36 windows × 2
inputs) plus raw fetch and blending ≈ 6–8 min. Probes behind the recipe (`out/probe_full14`):
base full-template convert at 14 steps changed ~86 % of pixels with mean saturation 0.38
(proxyinput) / 0.32 (whitebox), vs 0.21 / 0.25 for the LoRA quadrant render; base + quadrant
template + convert prompt instead painted a noisy quadrant unrelated to the raw tile (geometry
correlation 0.14), so the full red-outlined template is required.

### Earlier grid runs (superseded)

Runs 3 and 4 used the LoRA + quadrant infill template (aligned neighbours) — the AI restyle was
too weak (overviews look almost identical to raw), so they were replaced. Kept in R2: run 3
`20261225-190304-newyork` (40 steps, 1324.5 s), run 4 `20261225-192935-newyork` (14 steps,
600.5 s). Residual whitebox row seams in those runs come from the raw whitebox PMTiles: for column
x=9650, y=12311..12319 the raw tile boundary diffs alternate 50.2 / 8.5 / 52.9 / 18.7 / 56.9 /
23.2 / 59.7 / 23.2 against an interior row diff of 22.2.

## What is in here

| path | purpose |
|---|---|
| `render.py` | **Modal app `qwenrender`** — reads the PMTiles from R2 (range reads), builds the infill template, generates base + LoRA images for each input, writes PNGs + `report.json` to the `qwen-lora-out` volume (`/out/qwenrender/<run_id>/`) and optionally uploads to R2 `qwenrender/<city>/<run_id>/`. |
| `pmtiles_r2.py` | Minimal PMTiles v3 reader over the S3 API (header, root + leaf directories, Hilbert tile ids) and `stitch_tile_block()`. Verified byte-identical against tiles fetched with `pmtiles` (JS). |
| `.github/workflows/render.yml` | `workflow_dispatch` job that sets up the Modal `r2-globe` secret, runs `modal run render.py`, and uploads `out/` as an artifact. |
| `train_full.py` | Full Qwen-Image-2.1 LoRA fine-tune on the isometric omni_v04 infill dataset (290 pairs) — the run that produced the LoRA used here (r32/1024, 580 steps, ckpt-435 recommended). |
| `qwen_ab_smoke.py`, `train_smoke.py`, `vendor/` | Original A/B inference and training smoke scripts plus the vendored diffusers trainer. |
| `data/` | A few sample omni_v04 pairs and a generation target for reference/offline checks. |

## Render pipeline (`render_compare` on Modal, H100)

1. **Inputs** — open `data/<city>-2d/<city>-{proxyinput,whitebox}.pmtiles`, stitch the (2r+1)² block of z15 tiles around `lat/lon` → 1536² → 1024² (display/metrics), and read the native z15 tile at the center (quadrant template).
2. **Template** — `quadrant`: fetch the 2×2 isometric pixel-art tiles at the same tile coordinates from `data/<city>-2d/<city>-isometric.pmtiles`, paste the raw tile into the infill quadrant, draw the 2px red border. `full`: red border around the whole stitched input. `raw`: unchanged.
3. **Base** — `QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", dtype=torch.bfloat16)`, 40 steps, seed 42, template + prompt (Qwen-Image-2.1 wants no CFG: `true_cfg_scale=1.0`).
4. **LoRA** — `load_lora_weights("/out/qwen-image-2.1-omni-v04-r32-1024/checkpoint-435/pytorch_lora_weights.safetensors")`, `set_adapters(["isometric"], [1.0])`, same seed/prompt/template.
5. **Outputs** — per input:
   - quadrant: `<kind>__tile.png` (raw 512 tile), `<kind>__template_quadrant.png` (outlined raw quadrant), `<kind>__ref_quadrant.png` (the original isometric layer tile at that spot, for reference), `<kind>__lora_quadrant.png` (LoRA-rendered quadrant, 512²), `<kind>__lora.png` (full 1024 output, context + rendered quadrant), `<kind>__base.png` (no LoRA, optional);
   - full/raw: `<kind>__input.png`, `<kind>__template.png`, `<kind>__base.png`, `<kind>__lora.png`;
   - shared: `context_block.png` (quadrant context frame), `grid.png` (rows = proxyinput/whitebox), `report.json` (per-image stats: mean RGB, HSV saturation/value, dark fraction, red-border fraction, edge strength/fraction, quantized colour count, MAE vs input/base/raw tile, timings).
6. **Storage** — Modal volume `qwen-lora-out`: `/out/qwenrender/<run_id>/`; R2 (when `upload`): `s3://globe/qwenrender/<city>/<run_id>/`; GitHub artifact `qwenrender-<city>-<template>-<run_number>` (the local entrypoint writes `./out/<run_id>/`).

The LoRA weights live on the Modal volume `qwen-lora-out` at
`/out/qwen-image-2.1-omni-v04-r32-1024/{pytorch_lora_weights.safetensors,checkpoint-{145,290,435,580}/pytorch_lora_weights.safetensors}`
(`checkpoint-435` had the best eval MAE in training: 15.47 vs base 28.23).

## Running

Local (Modal CLI signed in, secret `r2-globe` present):

```bash
python -m modal run render.py                                   # quadrant template (default)
python -m modal run render.py --quadrant 0 --seed 42            # infill the top-left quadrant instead
python -m modal run render.py --template full                    # whole-tile red-border template
python -m modal run render.py --template raw --no-include-base   # legacy: no border
python -m modal run render.py --template full --desat 0.5 --noise 1.0 --gamma-crush 1.0
python -m modal run render.py --no-upload --lora-weight 1.2
```

GitHub Actions: **Actions → qwenrender → Run workflow**, inputs `city`, `template`, `quadrant`,
`context_key`, `lat`, `lon`, `zoom`, `radius`, `seed`, `steps`, `lora_checkpoint`,
`lora_weight`, `prompt`, `border_width`, `desat`, `noise`, `gamma_crush`, `include_base`,
`upload_r2`. Or:

```bash
gh workflow run render.yml -R ayeeff/qwenrender -f city=newyork -f template=quadrant -f steps=40 -f include_base=true -f upload_r2=true
```

### Required Modal secret

`r2-globe` with env vars `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET=globe`
(R2 credentials with read/write on the `globe` bucket). The workflow recreates it on every run from
the GitHub repository secrets `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `R2_ACCOUNT_ID`,
`R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`.

```bash
python -m modal secret create r2-globe --force \
  R2_ACCOUNT_ID=... R2_ACCESS_KEY_ID=... R2_SECRET_ACCESS_KEY=... R2_BUCKET=globe
```

## Outputs of the default run

- `s3://globe/qwenrender/newyork/<run_id>/{context_block,grid}.png`, `proxyinput__{tile,template_quadrant,ref_quadrant,lora_quadrant,lora,base}.png`, `whitebox__{...}.png`, `report.json`
- Modal volume `qwen-lora-out` at `/out/qwenrender/<run_id>/` (same files)
- GitHub Actions artifact `qwenrender-newyork-quadrant-<run_number>`

## Notes

- The R2 isometric layer (`newyork-isometric.pmtiles`) uses its own isometric tile coordinates, so
  its tile at the same (z, x, y) index is *not* the same geography as the proxyinput/whitebox tile —
  it provides the pixel-art style/linework context, not a geographic match. For seam-perfect tiles
  the isometric app instead grows the map outward from already-generated (aligned) quadrants
  (`generation/infill_template.py`, `generation/automatic_generation.py`).
- The visible seam in the single-tile outputs is the template's quadrant boundary (e.g. the lines
  at x=512 / y=512 in the 1024 frame): the three context quadrants come from R2's isometric layer
  at the same z/x/y index but a different scene/scale/orientation than the raw tile, so streets
  and water do not continue across the boundary where the generated quadrant begins. `--grid`
  removes it by using aligned, already-generated neighbours as the context quadrants.
- `proxyinput` is a flat 2D map: the LoRA renders it as pixel-art street blocks with warm roof
  colours, but with little building height and colours muted compared with the context tiles.
  `whitebox` carries axonometric building geometry, so the LoRA renders isometric buildings with
  facades, green parks and the river/bridges still in place, kept in a grey palette.
- The context tiles' building scale does not match the z15 raw tiles (they show much smaller,
  denser buildings), so the LoRA cannot transfer image2's density from context: it borrows the
  linework/colour style and applies it to the larger raw-tile buildings. The base (no-LoRA) model
  instead ignores the raw tile and invents a dense miniature city that visually resembles image2
  more, but is not a rendering of this tile.

## Verified result (workflow run 2, commit `adf926a`)

CI run 2 (`qwenrender newyork · quadrant · 40 steps · run 2`, run id `20261225-144106-newyork`,
R2 `s3://globe/qwenrender/newyork/20261225-144106-newyork/` = 15 objects: 14 PNG + `report.json`,
artifact `qwenrender-newyork-quadrant-2`, 22.1 MB) finished `success` on commit `adf926a` with
`template=quadrant`, `quadrant=3` (BR), `steps=40`, `seed=42`, LoRA `checkpoint-435` weight 1.0,
infill prompt. Center tile z15/9650/12315; all 4 context isometric tiles found; `render_s=93.2`.

Metrics on the 512² rendered quadrant (lapvar = variance of the 4-neighbour Laplacian on grayscale;
"context" = the isometric reference quadrant; colour counts use the report's 4-bit-per-channel
`colors_q4`):

| input | changed vs raw tile | MAE vs raw tile | MAE vs base quadrant | gray corr vs raw tile | lapvar raw / lora / context | mean sat raw / lora / context | colors_q4 raw / lora / context |
|---|---|---|---|---|---|---|---|
| proxyinput | 48.4 % | 16.20 | 48.14 | 0.894 | 9802 / 6810 / 8111 | 0.240 / 0.210 / 0.298 | 523 / 530 / 725 |
| whitebox | 52.0 % | 26.79 | 39.88 | 0.609 | 6103 / 5935 / 8111 | 0.238 / 0.247 / 0.298 | 554 / 688 / 725 |

Earlier runs, for comparison:

- Run 1 (`20261225-135630-newyork`, `template=raw`: whole stitched input, no red border, no
  context): the LoRA changed only 33.7 % (proxyinput, MAE vs input 10.8) / 30.7 % (whitebox,
  MAE 11.58) of pixels; saturation barely moved (0.307 vs 0.327; 0.220 vs 0.228) — a clean-up copy
  of the input, which is the "barely rendered anything" symptom.
- Run `20261225-141804-newyork` (`template=full`: whole tile outlined in red + convert prompt):
  the LoRA removed the red border (`red_frac` 0) but still mostly copied the input — 34.5 % /
  29.4 % changed, MAE vs input 11.11 / 11.21, saturation still ~unchanged.
- Run 2 (`template=quadrant`): border removed (`red_frac` 0.0156 → 0) and the LoRA restyles about
  half of the outlined quadrant. It **follows the raw tile's geometry** (gray correlation 0.609
  whitebox, 0.894 proxyinput) — the base model shows no such following (correlation ≈ 0.01–0.04).

Honest verdict on "detailed render like image2": the quadrant template fixes the copy-only failure
and gives coherent pixel art, but the LoRA-rendered quadrant is still **less detailed and less
colourful than the context tiles / image2** — lapvar and mean saturation sit below the raw tile
and well below context (8111 / 0.298), and colors_q4 stays near the raw tile. Visually: proxyinput
→ coloured roof blocks with little building height; whitebox → grey isometric buildings plus
parks/river. The base model (no LoRA) on the same template paints a denser, more colourful
miniature city (whitebox base-quadrant mean sat 0.336) that looks closer to image2, but it ignores
the whitebox/proxyinput geometry (corr ≈ 0.01), so it is not a rendering of this tile.

What is still needed for image2-level output: a scale-consistent, aligned context (neighbour tiles
from the same generated grid, as in the isometric repo's iterative growth — not R2's misaligned
isometric layer); a raw input carrying both geometry and colour (e.g. a colourised whitebox); or
more LoRA tuning (weight/steps/checkpoint) / the isometric repo's newer Nano Banana template +
render_256 + whitebox pipeline. None of these is implemented in this repo yet.