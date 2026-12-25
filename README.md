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
image as finished context: it just cleaned it up (MAE vs input ≈ 11, saturation unchanged).
Adding the red border alone only made it remove the border. The infill template options below fix
that; with `template=quadrant` the LoRA renders the outlined raw quadrant as detailed pixel art
matching the isometric context (whitebox → dense pixel-art isometric buildings).

## Templates (`render.py --template`)

| template | 1024×1024 model input | default prompt |
|---|---|---|
| `quadrant` (default) | 2×2 block of z<zoom> tiles: three quadrants are pixel-art tiles from `newyork-isometric.pmtiles` (context), one quadrant (default bottom-right, `--quadrant 0..3` = TL,TR,BL,BR) is the **raw input tile** (native z15 tile from proxyinput/whitebox) and is outlined in red (2 px). | infill prompt |
| `full` | the stitched raw input (3×3 tiles → 1536² → 1024²) with a red border around the whole tile (training `TYPE_FULL`). | convert prompt |
| `raw` | the stitched raw input with no border at all (legacy behaviour). | convert prompt |

Optional "Perfect Corruption" on the raw region (all templates): `--desat`, `--noise`,
`--gamma-crush` (0..1, applied in that order exactly like `image_preprocessing.py`).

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
- `proxyinput` is a flat 2D map: the LoRA renders it as a dense pixel-art neighbourhood with
  warm, varied roof colours, streets and trees (closest to the image2 palette, but little real
  building height). `whitebox` carries axonometric building geometry, so the LoRA renders
  detailed isometric buildings with facades, green parks and the river/bridges still in place
  (kept in the whitebox's muted gray palette).

## Verified result (workflow run 2, commit `adf926a`)

CI run 2 (`qwenrender newyork · quadrant · 40 steps · run 2`, run id `20261225-144106-newyork`,
R2 `s3://globe/qwenrender/newyork/20261225-144106-newyork/`, artifact
`qwenrender-newyork-quadrant-2`) succeeded with `template=quadrant`, `quadrant=3` (BR),
`steps=40`, `seed=42`, LoRA `checkpoint-435` weight 1.0, infill prompt. Center tile z15/9650/12315;
all 4 context isometric tiles found; `render_s=93.2`. The rendered quadrant is no longer a copy of
the raw tile:

| input | `changed_frac_vs_raw_tile` | `mae_vs_raw_tile` | `mae_vs_base_quadrant` | `lora_quadrant` edge_str / colors_q4 |
|---|---|---|---|---|
| proxyinput | 48.4 % | 16.20 | 48.14 | 21.81 / 530 |
| whitebox | 52.0 % | 26.79 | 39.88 | 20.83 / 688 |

Compare run 1 (unbordered whole image, no context): LoRA changed only 34.5 % / 29.4 % of pixels
(MAE vs input 11.1 / 11.2, saturation basically unchanged), which is why the LoRA looked like it
"barely rendered anything". With the training template it restyles half the outlined quadrant
into detailed pixel art and the red border is fully removed (`red_frac` 0.0156 → 0).
