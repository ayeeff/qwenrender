# qwenrender

Render **isometric.nyc-style** city visuals from the R2 `globe` PMTiles archives with the
fine-tuned **Qwen-Image-2.1** LoRA, on Modal H100, driven by GitHub Actions.

This repo was assembled from `D:\github\qwen_lora_ab` (the LoRA A/B + full fine-tune workspace).
For the same lat/lon it renders two R2 inputs and compares them side by side:

| input | R2 key | look |
|---|---|---|
| `proxyinput` | `data/<city>-2d/<city>-proxyinput.pmtiles` | flat top-down orthographic z15 basemap (512×512 WebP) |
| `whitebox` | `data/<city>-2d/<city>-whitebox.pmtiles` | axonometric iso3d whitebox built from proxyinput + Overture buildings |

(These two keys are the `data/newyork-2d/` entries listed in `D:\github\osm_eu\scripts\pmtiles-master-list.json`.)

## What is in here

| path | purpose |
|---|---|
| `render.py` | **Modal app `qwenrender`** — reads both PMTiles from R2 (range reads), stitches a (2r+1)² z15 tile block, resizes to 1024², generates base + LoRA images for each input, writes PNGs + `report.json` to the `qwen-lora-out` volume (`/out/qwenrender/<run_id>/`) and optionally uploads to R2 `qwenrender/<city>/<run_id>/`. |
| `pmtiles_r2.py` | Minimal PMTiles v3 reader over the S3 API (header, root + leaf directories, Hilbert tile ids) and `stitch_tile_block()`. Verified byte-identical against tiles fetched with `pmtiles` (JS). |
| `.github/workflows/render.yml` | `workflow_dispatch` job that sets up the Modal `r2-globe` secret, runs `modal run render.py`, and uploads `out/` as an artifact. |
| `train_full.py` | Full Qwen-Image-2.1 LoRA fine-tune on the isometric omni_v04 infill dataset (290 pairs) — the run that produced the LoRA used here (r32/1024, 580 steps, ckpt-435 recommended). |
| `qwen_ab_smoke.py`, `train_smoke.py`, `vendor/` | Original A/B inference and training smoke scripts plus the vendored diffusers trainer. |
| `data/` | A few sample omni_v04 pairs and a generation target for reference/offline checks. |

## Render pipeline (`render_compare` on Modal, H100)

1. **Inputs** — for `kind` in (`proxyinput`, `whitebox`): open `s3://globe/data/<city>-2d/<city>-<kind>.pmtiles` with `R2Pmtiles`, fetch the (2·radius+1)² block of z15 tiles around `lat/lon` (center tile for NYC default = `z15/9650/12315`), paste 512 px tiles into a 1536×1536 canvas, LANCZOS-resize to 1024×1024.
2. **Base** — `QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", dtype=torch.bfloat16)`, 40 steps, seed 42, prompt = training prompt (unless overridden).
3. **LoRA** — `load_lora_weights("/out/qwen-image-2.1-omni-v04-r32-1024/checkpoint-435/pytorch_lora_weights.safetensors")`, `set_adapters(["isometric"], [1.0])`, same seed/prompt.
4. **Outputs** — `<kind>__input.png`, `<kind>__base.png`, `<kind>__lora.png` (1024²), `grid.png` (rows = proxyinput/whitebox, cols = input | base | lora), `report.json` with per-image stats (mean RGB, HSV saturation/value, dark fraction, MAE vs input/base) and timings.
5. **Storage** — Modal volume `qwen-lora-out`: `/out/qwenrender/<run_id>/`; R2 (when `upload`): `s3://globe/qwenrender/<city>/<run_id>/`; GitHub artifact `qwenrender-<city>-<run_number>` (the local entrypoint writes `./out/<run_id>/`).

The LoRA weights live on the Modal volume `qwen-lora-out` at
`/out/qwen-image-2.1-omni-v04-r32-1024/{pytorch_lora_weights.safetensors,checkpoint-{145,290,435,580}/pytorch_lora_weights.safetensors}`
(`checkpoint-435` had the best eval MAE in training: 15.47 vs base 28.23).

## Running

Local (Modal CLI signed in, secret `r2-globe` present):

```bash
python -m modal run render.py
python -m modal run render.py --city newyork --steps 40 --seed 42
python -m modal run render.py --no-include-base --no-upload --prompt "isometric pixel art city block"
python -m modal run render.py --lora-path /out/qwen-image-2.1-omni-v04-r32-1024/checkpoint-435/pytorch_lora_weights.safetensors --lora-weight 1.0
```

GitHub Actions: **Actions → qwenrender → Run workflow**, inputs `city`, `lat`, `lon`, `zoom`,
`radius`, `seed`, `steps`, `lora_checkpoint`, `lora_weight`, `prompt`, `include_base`, `upload_r2`.
Or:

```bash
gh workflow run render.yml -R ayeeff/qwenrender -f city=newyork -f steps=40 -f include_base=true -f upload_r2=true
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

- `s3://globe/qwenrender/newyork/<run_id>/{proxyinput__input,proxyinput__base,proxyinput__lora,whitebox__input,whitebox__base,whitebox__lora,grid}.png` + `report.json`
- Modal volume `qwen-lora-out` at `/out/qwenrender/<run_id>/` (same files)
- GitHub Actions artifact `qwenrender-newyork-<run_number>`
