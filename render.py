"""Render isometric comparisons for a city with the fine-tuned Qwen-Image-2.1 LoRA.

Two R2 (bucket "globe") PMTiles inputs are compared for the same lat/lon block:
  data/<city>-2d/<city>-proxyinput.pmtiles   flat orthographic z15 basemap
  data/<city>-2d/<city>-whitebox.pmtiles     axonometric iso3d whitebox built from proxyinput

The LoRA (Qwen-Image-2.1, omni_v04 r32/1024) was trained as an *omni infill* editor, mirroring
src/isometric_nyc/synthetic_data/create_omni_dataset.py in the isometric repo:
  - 1024x1024 template built from 512x512 quadrants
  - raw render pixels occupy the region to generate: full tile (20%), quadrant (18%), half (17%),
    middle strip (15%), strips (10%), rect infill (20%)
  - the raw region is ALWAYS outlined by a 2px pure-red border (255,0,0)
  - target = pixel-art "<isometric nyc pixel art>" render; prompt names the outlined section and
    asks to remove the border (or "Convert the input image to <isometric nyc pixel art>" for the
    render->generation pairs built by create_v04_csv_flat.py)
Without the red outline the LoRA treats the whole image as finished context and barely changes it,
and without pixel-art context it only cleans up the raw pixels instead of rendering detail. So
render.py builds the same templates the model was trained on:

  template="quadrant" (default, the isometric.nyc recipe):
      1024x1024 frame = 2x2 block of z<zoom> tiles. One quadrant is the raw input tile (default:
      bottom-right, --quadrant 0..3 = TL,TR,BL,BR) outlined in red; the other three quadrants are
      existing pixel-art tiles from R2 data/<city>-2d/<city>-isometric.pmtiles as style/context.
      The LoRA then renders the outlined quadrant as detailed pixel art matching the context.
  template="full":
      1024x1024 stitched raw input + red border around the whole tile (training TYPE_FULL).
  template="raw":
      legacy behaviour: the stitched 1024 raw input with no border at all.

For each input the remote H100 function generates a base (no LoRA) image and a LoRA image
(default LoRA: checkpoint-435 on the "qwen-lora-out" volume), writes PNGs + report.json to
/out/qwenrender/<run_id>/ on that volume, optionally uploads them to R2 under
qwenrender/<city>/<run_id>/, and returns the files to this local entrypoint which writes them to
./out/<run_id>/.

Examples:
    python -m modal run render.py                                  # quadrant template (default)
    python -m modal run render.py --template full --no-include-base
    python -m modal run render.py --template raw --prompt "Convert the input image to <isometric nyc pixel art>"
    python -m modal run render.py --quadrant 0 --zoom 15 --radius 1 --seed 42
    python -m modal run render.py --template full --desat 0.5 --noise 1.0 --gamma-crush 1.0
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
import traceback
from pathlib import Path

import modal

APP_NAME = "qwenrender"
GPU = "H100"
MODEL = "Qwen/Qwen-Image-2.1"
HF_HOME = "/cache/huggingface"
OUT_VOL = "/out"
DEFAULT_LORA = "/out/qwen-image-2.1-omni-v04-r32-1024/checkpoint-435/pytorch_lora_weights.safetensors"
DEFAULT_PROMPT_INFILL = (
    "Fill in the outlined section with the missing pixels corresponding to the "
    "<isometric nyc pixel art> style, removing the border and exactly following "
    "the shape/style/structure of the surrounding image (if present)."
)
DEFAULT_PROMPT_CONVERT = "Convert the input image to <isometric nyc pixel art>"
KINDS = ("proxyinput", "whitebox")
TEMPLATES = ("quadrant", "full", "raw")
QUAD_NAMES = ("TL", "TR", "BL", "BR")

HERE = Path(__file__).parent

cache_vol = modal.Volume.from_name("qwen-image-hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("qwen-lora-out", create_if_missing=True)

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch>=2.4.0",
        "torchvision",
        "transformers>=5.17",
        "git+https://github.com/huggingface/diffusers",
        "accelerate",
        "peft",
        "pillow",
        "numpy",
        "huggingface_hub",
        "boto3>=1.34",
    )
    .env(
        {
            "HF_HOME": HF_HOME,
            "HF_HUB_CACHE": f"{HF_HOME}/hub",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_file(str(HERE / "pmtiles_r2.py"), "/root/pmtiles_r2.py")
)

BORDER_RED = (255, 0, 0)


def _r2_client():
    import boto3

    acct = os.environ["R2_ACCOUNT_ID"]
    return boto3.client(
        "s3",
        endpoint_url=f"https://{acct}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def _landcover_parts(arr):
    """arr: float32 HxWx3 in 0..255 (raw tiles). Returns (water, park) bool masks.

    Calibrated on the R2 z15 tiles: water is a saturated blue (hue ~203-206, sat ~0.8),
    parks/forests are green (hue ~86-108, sat ~0.33-0.53); roofs/streets are grey/red/orange/slate.
    """
    import numpy as np

    a = arr / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    df = mx - mn
    sat = np.where(mx > 0, df / np.maximum(mx, 1e-6), 0.0)
    hue = np.zeros_like(mx)
    m = df > 1e-6
    idx = m & (mx == r)
    hue[idx] = (60.0 * ((g[idx] - b[idx]) / df[idx])) % 360.0
    idx = m & (mx == g) & (mx != r)
    hue[idx] = 60.0 * ((b[idx] - r[idx]) / df[idx]) + 120.0
    idx = m & (mx == b) & (mx != r) & (mx != g)
    hue[idx] = 60.0 * ((r[idx] - g[idx]) / df[idx]) + 240.0
    water = (hue >= 188.0) & (hue <= 225.0) & (sat >= 0.45) & (mx >= 0.30)
    park = (hue >= 65.0) & (hue <= 160.0) & (sat >= 0.28) & (mx >= 0.25)
    return water, park


def _landcover_mask(arr):
    w, p = _landcover_parts(arr)
    return w | p


def _corrupt(img, desat: float, noise: float, gamma_crush: float, seed: int):
    """Port of isometric_nyc.generation.image_preprocessing.apply_preprocessing (RGB in, RGB out)."""
    import numpy as np
    from PIL import Image

    out = img.convert("RGB")
    if desat > 0:
        a = np.asarray(out, dtype=np.float32)
        gray = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        blend = (1.0 - desat) * a + desat * np.stack([gray, gray, gray], axis=2)
        out = Image.fromarray(blend.astype(np.uint8))
    if noise > 0:
        rng = np.random.default_rng(seed)
        a = np.asarray(out, dtype=np.float32)
        mult = rng.normal(loc=1.0, scale=noise * 0.15, size=a.shape)
        out = Image.fromarray(np.clip(a * mult, 0, 255).astype(np.uint8))
    if gamma_crush > 0:
        a = np.asarray(out, dtype=np.float32) / 255.0
        gamma = 1.0 + gamma_crush * 0.8
        c = np.power(a, gamma)
        if gamma_crush > 0.5:
            c = c * (1.0 - (gamma_crush - 0.5) * 0.6)
        out = Image.fromarray((c * 255).astype(np.uint8))
    return out


def _draw_border(img, width: int, box=None):
    """Inset red outline like infill_template.TemplateBuilder._draw_border (box=(x0,y0,x1,y1))."""
    from PIL import ImageDraw

    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    x0, y0, x1, y1 = box if box else (0, 0, w - 1, h - 1)
    for i in range(max(0, int(width))):
        draw.rectangle([x0 + i, y0 + i, x1 - i, y1 - i], outline=BORDER_RED)
    return out


def _img_stats(arr):
    """arr: float32 HxWx3 in 0..255."""
    import numpy as np

    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    red = (arr[..., 0] > 200) & (arr[..., 1] < 70) & (arr[..., 2] < 70)
    gray = arr.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    q = (arr // 16).astype(np.int32)
    codes = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    return {
        "mean_rgb": [round(float(arr[..., i].mean()), 1) for i in range(3)],
        "mean_sat": round(float(sat.mean()), 4),
        "mean_val": round(float(mx.mean() / 255.0), 4),
        "frac_dark": round(float((mx < 40).mean()), 4),
        "red_frac": round(float(red.mean()), 5),
        "edge_str": round(float((gx.mean() + gy.mean()) / 2.0), 3),
        "edge_frac": round(float(((gx > 24).mean() + (gy > 24).mean()) / 2.0), 4),
        "colors_q4": int(np.unique(codes).size),
    }


def _run_grid(*, s3, bucket, report, cx, cy, zoom, city, iso_key, steps, seed, lora_path,
              lora_weight, border_width, grid_n, t_start, prompt, mask_water_parks=False):
    """Render a grid_n x grid_n block of z<zoom> tiles per input kind as detailed image2-style
    isometric pixel art using the base Qwen-Image-2.1 (no LoRA) on the full-template convert
    task: a 1024x1024 raw window outlined in red is converted with "Convert the input image to
    <isometric nyc pixel art>". Windows of 1024 raw px slide with overlap; each pixel is taken
    from exactly one window's core (hard Voronoi stitch, no cross-fade ghosting), so the grid
    stays aligned to the raw tiles (probe: base full-template
    convert at 14 steps gave the detailed colorful isometric city look; the LoRA/quadrant recipe
    barely restyled anything)."""
    import io
    import time

    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFilter
    from diffusers import QwenImage21Pipeline

    sys.path.insert(0, "/root")
    from pmtiles_r2 import R2Pmtiles

    TILE = 512
    WIN = 1024
    OVERLAP = 256
    FEATHER = OVERLAP // 2
    STRIDE = WIN - OVERLAP
    LP_SIGMA = 24
    half = grid_n // 2
    xs = list(range(cx - half, cx + half + 1))
    ys = list(range(cy - half, cy + half + 1))
    W = grid_n * TILE
    report["mode"] = "grid"
    report["grid"] = int(grid_n)
    report["grid_bounds"] = {"x": [xs[0], xs[-1]], "y": [ys[0], ys[-1]]}
    report["context_key"] = iso_key
    report["include_base"] = False
    report["model"] = "base (no LoRA)"
    report["prompt"] = prompt
    report["mask_water_parks"] = bool(mask_water_parks)
    report["grid_windows"] = {"win": WIN, "overlap": OVERLAP, "stride": STRIDE, "lp_sigma": LP_SIGMA,
                              "blend": "hard highpass (voronoi core) + feathered lowpass",
                              "mask": "water+parks restored from raw" if mask_water_parks else "none"}

    raws: dict = {}
    for kind in KINDS:
        key = f"data/{city}-2d/{city}-{kind}.pmtiles"
        t0 = time.time()
        arc = R2Pmtiles(s3, bucket, key)
        d: dict = {}
        missing: list = []
        for y in ys:
            for x in xs:
                b = arc.get_tile(zoom, x, y)
                if b is None:
                    missing.append([zoom, x, y])
                    continue
                im = Image.open(io.BytesIO(b)).convert("RGB")
                if im.size != (TILE, TILE):
                    im = im.resize((TILE, TILE), Image.LANCZOS)
                d[(x, y)] = im
        if missing:
            raise RuntimeError(f"{key}: missing {len(missing)} z{zoom} raw tiles in grid, e.g. {missing[:4]}")
        raws[kind] = d
        report.setdefault("inputs", {})[kind] = {
            "key": key, "tiles": len(d), "fetch_s": round(time.time() - t0, 1),
            "x": [xs[0], xs[-1]], "y": [ys[0], ys[-1]],
        }
        print(f"[qwenrender] grid raw {kind}: {len(d)} tiles z{zoom} x{xs[0]}..{xs[-1]} y{ys[0]}..{ys[-1]} in {time.time() - t0:.1f}s", flush=True)

    def positions(total, win, stride):
        if total <= win:
            return [0]
        pos = [0]
        while pos[-1] + win < total:
            nxt = min(pos[-1] + stride, total - win)
            if nxt <= pos[-1]:
                break
            pos.append(nxt)
        return pos

    wxs = positions(W, WIN, STRIDE)
    wys = positions(W, WIN, STRIDE)

    t0 = time.time()
    pipe = QwenImage21Pipeline.from_pretrained(MODEL, dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    pipe.to("cuda")
    report["pipe_load_s"] = round(time.time() - t0, 1)
    torch.cuda.reset_peak_memory_stats()
    print(f"[qwenrender] grid {grid_n}x{grid_n}: base pipeline loaded in {report['pipe_load_s']}s "
          f"(windows {len(wxs)}x{len(wys)}={len(wxs) * len(wys)} per kind)", flush=True)

    def png(im):
        bio = io.BytesIO()
        im.save(bio, format="PNG")
        return bio.getvalue()

    def ramp_weight(pos):
        w = np.ones(WIN, dtype=np.float32)
        if pos > 0:
            w[:FEATHER] *= np.linspace(0.0, 1.0, FEATHER, dtype=np.float32)
        if pos + WIN < W:
            w[-FEATHER:] *= np.linspace(1.0, 0.0, FEATHER, dtype=np.float32)
        return w

    def core_bounds(pos_list, total, win):
        centers = [p + win / 2.0 for p in pos_list]
        bounds = []
        for i, p in enumerate(pos_list):
            lo = 0 if i == 0 else int(round((centers[i - 1] + centers[i]) / 2.0))
            hi = total if i == len(pos_list) - 1 else int(round((centers[i] + centers[i + 1]) / 2.0))
            if lo < p or hi > p + win:
                raise RuntimeError(f"voronoi core [{lo},{hi}) outside window at {p}")
            bounds.append((lo, hi))
        return bounds

    x_bounds = core_bounds(wxs, W, WIN)
    y_bounds = core_bounds(wys, W, WIN)

    def seam_metrics(a, n, T=TILE):
        gw = gh = n
        bd = []
        for i in range(1, gw):
            idx = i * T
            bd.append(float(np.abs(a[:, idx] - a[:, idx - 1]).mean()))
        for j in range(1, gh):
            idx = j * T
            bd.append(float(np.abs(a[idx] - a[idx - 1]).mean()))
        vals = []
        for j in range(gh):
            for i in range(gw):
                cell = a[j * T:(j + 1) * T, i * T:(i + 1) * T]
                vals.append(float(np.abs(np.diff(cell, axis=1)).mean()))
                vals.append(float(np.abs(np.diff(cell, axis=0)).mean()))
        inner = float(np.mean(vals))
        b = float(np.mean(bd))
        return round(b, 2), round(inner, 2), round(b / max(inner, 1e-6), 3)

    files_small: dict = {}
    files_all: dict = {}
    report["grid_cells"] = {}
    for kind in KINDS:
        t_kind = time.time()
        raw_big = Image.new("RGB", (W, W), (24, 24, 24))
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                raw_big.paste(raws[kind][(x, y)], (i * TILE, j * TILE))
        # Multi-band stitch: high frequencies (building edges) are taken from exactly ONE
        # window's Voronoi core -> no ghosted buildings; low frequencies (overall tone / water
        # colour) are feather-blended across the overlaps -> no rectangular tone blocks.
        hp_canvas = np.zeros((W, W, 3), dtype=np.float32)
        lp_sum = np.zeros((W, W, 3), dtype=np.float32)
        lp_w = np.zeros((W, W, 1), dtype=np.float32)
        n = 0
        total = len(wxs) * len(wys)
        masked_windows = 0
        masked_px = 0
        for wy in wys:
            for wx in wxs:
                n += 1
                crop = raw_big.crop((wx, wy, wx + WIN, wy + WIN))
                tin = _draw_border(crop, border_width)
                out = pipe(
                    prompt=prompt, image=tin, num_inference_steps=steps,
                    generator=torch.Generator("cuda").manual_seed(seed),
                ).images[0]
                out = out.convert("RGB") if out.mode != "RGB" else out
                if mask_water_parks:
                    # Masking: water and parks/forests are restored from the raw window so the
                    # convert pass cannot keep invented buildings/ships/bridges there.
                    src_arr = np.asarray(crop, dtype=np.float32)
                    m = _landcover_mask(src_arr)
                    if m.any():
                        out_arr = np.asarray(out, dtype=np.float32).copy()
                        out_arr[m] = src_arr[m]
                        out = Image.fromarray(out_arr.astype(np.uint8), mode="RGB")
                        masked_windows += 1
                        masked_px += int(m.sum())
                arr_hi = np.asarray(out, dtype=np.float32)
                arr_lp = np.asarray(out.filter(ImageFilter.GaussianBlur(radius=LP_SIGMA)), dtype=np.float32)
                arr_hp = arr_hi - arr_lp
                x0, x1 = x_bounds[wxs.index(wx)]
                y0, y1 = y_bounds[wys.index(wy)]
                hp_canvas[y0:y1, x0:x1] = arr_hp[y0 - wy:y1 - wy, x0 - wx:x1 - wx]
                wgt = (ramp_weight(wy)[:, None] * ramp_weight(wx)[None, :])[:, :, None]
                lp_sum[wy:wy + WIN, wx:wx + WIN] += arr_lp * wgt
                lp_w[wy:wy + WIN, wx:wx + WIN] += wgt
                if n % len(wxs) == 0 or n == total:
                    print(f"[qwenrender] grid {kind} window {n}/{total} at ({wx},{wy}) elapsed={time.time() - t_kind:.0f}s", flush=True)
        merged = np.clip(hp_canvas + lp_sum / np.maximum(lp_w, 1e-6), 0, 255).astype(np.uint8)
        del hp_canvas, lp_sum, lp_w
        big = Image.fromarray(merged, mode="RGB")
        arr = merged.astype(np.float32)
        red = float(((arr[..., 0] > 200) & (arr[..., 1] < 70) & (arr[..., 2] < 70)).mean())
        seam_b, inner_b, seam_r = seam_metrics(arr, grid_n)
        wb_diffs = []
        for (xb0, xb1) in x_bounds[:-1]:
            wb_diffs.append(float(np.abs(arr[:, xb1] - arr[:, xb1 - 1]).mean()))
        for (yb0, yb1) in y_bounds[:-1]:
            wb_diffs.append(float(np.abs(arr[yb1] - arr[yb1 - 1]).mean()))
        win_seam = round(float(np.mean(wb_diffs)), 2) if wb_diffs else 0.0
        win_ratio = round(win_seam / max(inner_b, 1e-6), 3)
        del arr, merged
        big_small = big.resize((1024, 1024), Image.LANCZOS)
        raw_small = raw_big.resize((1024, 1024), Image.LANCZOS)
        full_name = f"{kind}__grid{grid_n}x{grid_n}.png"
        ov_name = f"{kind}__grid{grid_n}x{grid_n}_overview.png"
        raw_name = f"{kind}__grid{grid_n}x{grid_n}_raw_overview.png"
        raw_full_name = f"{kind}__grid{grid_n}x{grid_n}_raw.png"
        files_all[full_name] = png(big)
        files_all[ov_name] = png(big_small)
        files_all[raw_name] = png(raw_small)
        files_all[raw_full_name] = png(raw_big)
        files_small[ov_name] = files_all[ov_name]
        files_small[raw_name] = files_all[raw_name]
        files_small[raw_full_name] = files_all[raw_full_name]
        report["grid_cells"][kind] = {
            "windows": total,
            "time_s": round(time.time() - t_kind, 1),
            "seam_boundary_diff": seam_b,
            "interior_adjacent_diff": inner_b,
            "seam_ratio": seam_r,
            "window_seam_diff": win_seam,
            "window_seam_ratio": win_ratio,
            "red_frac": round(red, 6),
            "full_png": full_name,
            "full_png_bytes": len(files_all[full_name]),
            "full_px": [W, W],
            "overview": ov_name,
            "raw_overview": raw_name,
            "raw_png": raw_full_name,
            "raw_png_bytes": len(files_all[raw_full_name]),
        }
        if mask_water_parks:
            _wm, _pm = _landcover_parts(np.asarray(raw_small, dtype=np.float32))
            report["grid_cells"][kind]["mask_water_frac"] = round(float(_wm.mean()), 4)
            report["grid_cells"][kind]["mask_park_frac"] = round(float(_pm.mean()), 4)
            report["grid_cells"][kind]["masked_windows"] = masked_windows
            report["grid_cells"][kind]["masked_px_in_windows"] = masked_px
        print(f"[qwenrender] grid {kind} done in {report['grid_cells'][kind]['time_s']}s "
              f"seam={seam_b} vs interior={inner_b} ratio={seam_r} red={red:.6f} bytes={len(files_all[full_name])}", flush=True)

    ov = 1024
    sheet = Image.new("RGB", (2 * ov, 2 * (ov + 28)), (24, 24, 24))
    dr = ImageDraw.Draw(sheet)
    for r_i, kind in enumerate(KINDS):
        for c_i, suffix in enumerate(("raw_overview", "overview")):
            name = f"{kind}__grid{grid_n}x{grid_n}_{suffix}.png"
            label = f"{kind} | original source (raw)" if suffix == "raw_overview" else f"{kind} | render"
            dr.text((c_i * ov + 8, r_i * (ov + 28) + 6), label, fill=(240, 240, 240))
            sheet.paste(Image.open(io.BytesIO(files_small[name])), (c_i * ov, r_i * (ov + 28) + 28))
    cmp_name = f"grid{grid_n}x{grid_n}_compare.png"
    files_small[cmp_name] = png(sheet)
    files_all[cmp_name] = files_small[cmp_name]
    report["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    return files_small, files_all


@app.function(
    image=image,
    gpu=GPU,
    timeout=7200,
    secrets=[modal.Secret.from_name("r2-globe")],
    volumes={"/cache": cache_vol, OUT_VOL: out_vol},
)
def render_compare(
    run_id: str = "",
    city: str = "newyork",
    lat: float = 40.754004,
    lon: float = -73.9709473,
    zoom: int = 15,
    radius: int = 1,
    tile_size: int = 512,
    size: int = 1024,
    seed: int = 42,
    steps: int = 40,
    include_base: bool = True,
    upload: bool = True,
    prompt: str = "",
    lora_path: str = DEFAULT_LORA,
    lora_weight: float = 1.0,
    bucket: str = "",
    template: str = "quadrant",
    quadrant: int = 3,
    context_key: str = "",
    border_width: int = 2,
    desat: float = 0.0,
    noise: float = 0.0,
    gamma_crush: float = 0.0,
    grid: int = 0,
    mask_water_parks: bool = False,
):
    report: dict = {"app": APP_NAME, "run_id": run_id, "city": city, "lat": lat, "lon": lon,
                    "zoom": zoom, "radius": radius, "tile_size": tile_size, "size": size,
                    "seed": seed, "steps": steps, "include_base": bool(include_base),
                    "lora_path": lora_path, "lora_weight": float(lora_weight),
                    "template": template, "quadrant": int(quadrant),
                    "border_width": int(border_width), "desat": float(desat), "noise": float(noise),
                    "gamma_crush": float(gamma_crush), "grid": int(grid)}
    files: dict[str, bytes] = {}
    t_start = time.time()
    try:
        import numpy as np
        import torch
        from PIL import Image, ImageDraw
        from diffusers import QwenImage21Pipeline

        sys.path.insert(0, "/root")
        from pmtiles_r2 import R2Pmtiles, lonlat_to_tile, stitch_tile_block

        if template not in TEMPLATES:
            raise ValueError(f"template must be one of {TEMPLATES}, got {template!r}")
        if int(quadrant) not in (0, 1, 2, 3):
            raise ValueError(f"quadrant must be 0..3 (TL,TR,BL,BR), got {quadrant}")
        if not run_id:
            run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{city}"
            report["run_id"] = run_id
        bucket = bucket or os.environ.get("R2_BUCKET", "globe") or "globe"
        report["bucket"] = bucket
        if (prompt or "").strip():
            prompt_text = prompt.strip()
        else:
            prompt_text = DEFAULT_PROMPT_INFILL if template == "quadrant" else DEFAULT_PROMPT_CONVERT
        report["prompt"] = prompt_text
        report["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        if not Path(lora_path).is_file():
            raise FileNotFoundError(f"LoRA weights not found on volume: {lora_path}")

        # ---- inputs from R2 PMTiles ------------------------------------------------
        s3 = _r2_client()
        cx, cy = lonlat_to_tile(lon, lat, zoom)
        report["center_tile"] = [cx, cy]
        grid_n = int(grid or 0)
        if grid_n:
            if grid_n < 3 or grid_n % 2 == 0:
                raise ValueError(f"grid must be an odd number >= 3, got {grid_n}")
            iso_key = context_key or f"data/{city}-2d/{city}-isometric.pmtiles"
            files_small, files_all = _run_grid(
                s3=s3, bucket=bucket, report=report, cx=cx, cy=cy, zoom=zoom, city=city,
                iso_key=iso_key, steps=steps, seed=seed, lora_path=lora_path,
                lora_weight=lora_weight, border_width=border_width, grid_n=grid_n,
                t_start=t_start, prompt=(prompt.strip() or DEFAULT_PROMPT_CONVERT),
                mask_water_parks=bool(mask_water_parks))
            prefix = f"qwenrender/{city}/{run_id}"
            if upload:
                uploaded = []
                try:
                    for name, data in files_all.items():
                        s3.put_object(Bucket=bucket, Key=f"{prefix}/{name}", Body=data, ContentType="image/png")
                        uploaded.append(f"{prefix}/{name}")
                    report["r2_uploaded"] = uploaded
                except Exception as exc:  # noqa: BLE001
                    report["r2_error"] = f"{type(exc).__name__}: {exc}"[:500]
            report["r2_prefix"] = f"s3://{bucket}/{prefix}/"
            out_dir = Path(OUT_VOL) / "qwenrender" / run_id
            out_dir.mkdir(parents=True, exist_ok=True)
            for name, data in files_all.items():
                (out_dir / name).write_bytes(data)
            report["volume_dir"] = str(out_dir)
            report["render_s"] = round(time.time() - t_start, 1)
            report["status"] = "done"
            report_bytes = json.dumps(report, indent=2).encode("utf-8")
            (out_dir / "report.json").write_bytes(report_bytes)
            out_vol.commit()
            if upload:
                try:
                    s3.put_object(Bucket=bucket, Key=f"{prefix}/report.json", Body=report_bytes,
                                  ContentType="application/json")
                    report.setdefault("r2_uploaded", []).append(f"{prefix}/report.json")
                except Exception as exc:  # noqa: BLE001
                    report["r2_error"] = f"{type(exc).__name__}: {exc}"[:500]
            return {"report": report, "files": files_small}
        raw_inputs: dict = {}     # 1024 stitched raw input (display / stats)
        raw_tiles: dict = {}      # native z<zoom> tile (quadrant template)
        model_inputs: dict = {}   # what the model actually sees
        report["inputs"] = {}

        # context block for the quadrant template: 2x2 isometric pixel-art tiles, TL/TR/BL/BR
        ctx_block = None
        ctx_missing: list = []
        if template == "quadrant":
            iso_key = context_key or f"data/{city}-2d/{city}-isometric.pmtiles"
            report["context_key"] = iso_key
            t0 = time.time()
            iso = R2Pmtiles(s3, bucket, iso_key)
            ctx_block = Image.new("RGB", (1024, 1024), (24, 24, 24))
            for i, (dx, dy) in enumerate(((-1, -1), (0, -1), (-1, 0), (0, 0))):
                b = iso.get_tile(zoom, cx + dx, cy + dy)
                if b is None:
                    ctx_missing.append([zoom, cx + dx, cy + dy])
                    continue
                im = Image.open(io.BytesIO(b)).convert("RGB")
                if im.size != (512, 512):
                    im = im.resize((512, 512), Image.LANCZOS)
                ctx_block.paste(im, ((i % 2) * 512, (i // 2) * 512))
            report["context"] = {"key": iso_key, "description": iso.metadata().get("description", ""),
                                 "tiles": [[zoom, cx - 1, cy - 1], [zoom, cx, cy - 1],
                                           [zoom, cx - 1, cy], [zoom, cx, cy]],
                                 "missing": ctx_missing, "fetch_s": round(time.time() - t0, 1)}
            print(f"[qwenrender] context {iso_key} missing={ctx_missing}", flush=True)

        qx0 = (int(quadrant) % 2) * 512
        qy0 = (int(quadrant) // 2) * 512
        qbox_border = (qx0, qy0, qx0 + 511, qy0 + 511)   # inclusive box for _draw_border
        qbox_crop = (qx0, qy0, qx0 + 512, qy0 + 512)     # PIL crop box (right/bottom exclusive)

        for kind in KINDS:
            key = f"data/{city}-2d/{city}-{kind}.pmtiles"
            t0 = time.time()
            arc = R2Pmtiles(s3, bucket, key)
            block, info = stitch_tile_block(arc, lat=lat, lon=lon, zoom=zoom, radius=radius,
                                            tile_size=tile_size)
            img = block.resize((size, size), Image.LANCZOS).convert("RGB")
            raw_inputs[kind] = img

            if template == "quadrant":
                b = arc.get_tile(zoom, cx, cy)
                if b is None:
                    raise RuntimeError(f"{key}: missing tile {zoom}/{cx}/{cy}")
                tile = Image.open(io.BytesIO(b)).convert("RGB")
                if tile.size != (512, 512):
                    tile = tile.resize((512, 512), Image.LANCZOS)
                raw_tiles[kind] = tile
                if ctx_block is None:
                    raise RuntimeError("context block not built")
                tin = ctx_block.copy()
                tin.paste(tile, (qx0, qy0))
                if desat > 0 or noise > 0 or gamma_crush > 0:
                    tin.paste(_corrupt(tile, desat, noise, gamma_crush, seed), (qx0, qy0))
                tin = _draw_border(tin, border_width, box=qbox_border)
            elif template == "full":
                tin = img
                if desat > 0 or noise > 0 or gamma_crush > 0:
                    tin = _corrupt(tin, desat, noise, gamma_crush, seed)
                tin = _draw_border(tin, border_width)
            else:
                tin = img
            model_inputs[kind] = tin
            meta = arc.metadata()
            report["inputs"][kind] = {
                "key": key,
                "description": meta.get("description", ""),
                "source": meta.get("source", ""),
                "min_zoom": arc.header["min_zoom"], "max_zoom": arc.header["max_zoom"],
                "tile_type": arc.header["tile_type"], "tile_compression": arc.header["tile_compression"],
                "stitch": info,
                "fetch_s": round(time.time() - t0, 1),
            }
            print(f"[qwenrender] {kind}: {info}", flush=True)

        # ---- model ----------------------------------------------------------------
        t0 = time.time()
        pipe = QwenImage21Pipeline.from_pretrained(MODEL, dtype=torch.bfloat16)
        pipe.set_progress_bar_config(disable=True)
        pipe.to("cuda")
        report["pipe_load_s"] = round(time.time() - t0, 1)
        torch.cuda.reset_peak_memory_stats()
        print(f"[qwenrender] pipeline loaded in {report['pipe_load_s']}s", flush=True)

        def _gen(img):
            out = pipe(
                prompt=prompt_text, image=img, num_inference_steps=steps,
                generator=torch.Generator("cuda").manual_seed(seed),
            ).images[0]
            return out.convert("RGB") if out.mode != "RGB" else out

        outputs: dict = {kind: {"input": raw_inputs[kind], "template": model_inputs[kind]} for kind in KINDS}
        if include_base:
            t0 = time.time()
            for kind in KINDS:
                outputs[kind]["base"] = _gen(model_inputs[kind])
                print(f"[qwenrender] base {kind} done at {time.time() - t0:.1f}s", flush=True)
            report["base_s"] = round(time.time() - t0, 1)

        pipe.load_lora_weights(lora_path, adapter_name="isometric")
        pipe.set_adapters(["isometric"], adapter_weights=[float(lora_weight)])
        t0 = time.time()
        for kind in KINDS:
            outputs[kind]["lora"] = _gen(model_inputs[kind])
            print(f"[qwenrender] lora {kind} done at {time.time() - t0:.1f}s", flush=True)
        report["lora_s"] = round(time.time() - t0, 1)
        torch.cuda.synchronize()
        report["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)

        # ---- derived crops / metrics ----------------------------------------------
        if template == "quadrant":
            for kind in KINDS:
                outputs[kind]["ref_quadrant"] = ctx_block.crop(qbox_crop)
                outputs[kind]["lora_quadrant"] = outputs[kind]["lora"].crop(qbox_crop)
                outputs[kind]["template_quadrant"] = model_inputs[kind].crop(qbox_crop)
                outputs[kind]["tile"] = raw_tiles[kind]
            cols = ["tile", "template_quadrant", "ref_quadrant", "lora_quadrant", "lora"]
            if include_base:
                cols.append("base")
            grid_cols = ["context", "tile", "template"] + (["base"] if include_base else []) + ["lora"]
            report["grid_cols"] = grid_cols
            report["metrics"] = {}
            for kind in KINDS:
                m = {}
                for name in ("input", "tile", "template", "template_quadrant", "ref_quadrant",
                             "lora_quadrant", "base", "lora"):
                    if name == "base" and not include_base:
                        continue
                    im = outputs[kind][name]
                    m[name] = _img_stats(np.asarray(im, dtype=np.float32))
                arr_raw_tile = np.asarray(raw_tiles[kind], dtype=np.float32)
                arr_q = np.asarray(outputs[kind]["lora_quadrant"], dtype=np.float32)
                arr_ref = np.asarray(outputs[kind]["ref_quadrant"], dtype=np.float32)
                m["lora_quadrant"]["mae_vs_raw_tile"] = round(float(np.abs(arr_q - arr_raw_tile).mean()), 2)
                m["lora_quadrant"]["changed_frac_vs_raw_tile"] = round(
                    float((np.abs(arr_q - arr_raw_tile).max(axis=2) > 16).mean()), 4)
                m["lora_quadrant"]["mae_vs_ref_tile"] = round(float(np.abs(arr_q - arr_ref).mean()), 2)
                if include_base:
                    arr_b = np.asarray(outputs[kind]["base"].crop(qbox_crop), dtype=np.float32)
                    m["lora_quadrant"]["mae_vs_base_quadrant"] = round(float(np.abs(arr_q - arr_b).mean()), 2)
                report["metrics"][kind] = m
        else:
            cols = ["input", "template"]
            if include_base:
                cols += ["base"]
            cols += ["lora"]
            grid_cols = list(cols)
            report["grid_cols"] = grid_cols
            report["metrics"] = {}
            for kind in KINDS:
                arrs = {name: np.asarray(outputs[kind][name], dtype=np.float32) for name in cols}
                stat = {name: _img_stats(arrs[name]) for name in cols}
                for name in cols:
                    if name in ("input", "template"):
                        continue
                    diff = np.abs(arrs[name] - arrs["input"])
                    stat[name]["mae_vs_input"] = round(float(diff.mean()), 2)
                    stat[name]["changed_frac_vs_input"] = round(float((diff.max(axis=2) > 16).mean()), 4)
                    if include_base and name != "base":
                        stat[name]["mae_vs_base"] = round(float(np.abs(arrs[name] - arrs["base"]).mean()), 2)
                report["metrics"][kind] = stat
        lo = np.asarray(outputs[KINDS[1]]["lora"], dtype=np.float32)
        pr = np.asarray(outputs[KINDS[0]]["lora"], dtype=np.float32)
        report["lora_whitebox_vs_proxyinput_mae"] = round(float(np.abs(lo - pr).mean()), 2)

        # ---- grid + files ----------------------------------------------------------
        tile, lab = 512, 28
        sheet = Image.new("RGB", (tile * len(grid_cols), (tile + lab) * len(KINDS)), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        for r_i, kind in enumerate(KINDS):
            y = r_i * (tile + lab)
            for c_i, cname in enumerate(grid_cols):
                x = c_i * tile
                draw.text((x + 8, y + 8), f"{kind} | {cname}", fill=(240, 240, 240))
                im = ctx_block if cname == "context" else outputs[kind][cname]
                sheet.paste(im.resize((tile, tile), Image.LANCZOS) if im.size != (tile, tile) else im,
                            (x, y + lab))

        for kind in KINDS:
            for name in cols:
                bio = io.BytesIO()
                outputs[kind][name].save(bio, format="PNG")
                files[f"{kind}__{name}.png"] = bio.getvalue()
        if template == "quadrant":
            bio = io.BytesIO()
            ctx_block.save(bio, format="PNG")
            files["context_block.png"] = bio.getvalue()
        bio = io.BytesIO()
        sheet.save(bio, format="PNG")
        files["grid.png"] = bio.getvalue()

        # ---- R2 upload -------------------------------------------------------------
        prefix = f"qwenrender/{city}/{run_id}"
        if upload:
            uploaded = []
            try:
                for name, data in files.items():
                    s3.put_object(Bucket=bucket, Key=f"{prefix}/{name}", Body=data,
                                  ContentType="image/png")
                    uploaded.append(f"{prefix}/{name}")
                report["r2_uploaded"] = uploaded
            except Exception as exc:  # noqa: BLE001
                report["r2_error"] = f"{type(exc).__name__}: {exc}"[:500]
        report["r2_prefix"] = f"s3://{bucket}/{prefix}/"

        # ---- volume write ----------------------------------------------------------
        out_dir = Path(OUT_VOL) / "qwenrender" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (out_dir / name).write_bytes(data)
        report["volume_dir"] = str(out_dir)
        report["render_s"] = round(time.time() - t_start, 1)
        report["status"] = "done"
        report_bytes = json.dumps(report, indent=2).encode("utf-8")
        (out_dir / "report.json").write_bytes(report_bytes)
        out_vol.commit()

        if upload:
            try:
                s3.put_object(Bucket=bucket, Key=f"{prefix}/report.json", Body=report_bytes,
                              ContentType="application/json")
                report.setdefault("r2_uploaded", []).append(f"{prefix}/report.json")
            except Exception as exc:  # noqa: BLE001
                report["r2_error"] = f"{type(exc).__name__}: {exc}"[:500]
    except Exception as exc:  # noqa: BLE001
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {exc}"[:800]
        report["trace"] = traceback.format_exc()[-2000:]
        report["render_s"] = round(time.time() - t_start, 1)
    return {"report": report, "files": files}


@app.local_entrypoint()
def main(
    run_id: str = "",
    city: str = "newyork",
    lat: float = 40.754004,
    lon: float = -73.9709473,
    zoom: int = 15,
    radius: int = 1,
    seed: int = 42,
    steps: int = 40,
    include_base: bool = True,
    upload: bool = True,
    prompt: str = "",
    lora_path: str = "",
    lora_weight: float = 1.0,
    template: str = "quadrant",
    quadrant: int = 3,
    context_key: str = "",
    border_width: int = 2,
    desat: float = 0.0,
    noise: float = 0.0,
    gamma_crush: float = 0.0,
    grid: int = 0,
    mask_water_parks: bool = False,
):
    if not prompt:
        prompt = os.environ.get("QWEN_PROMPT", "")
    if not run_id:
        run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{city}"
    print(f"[qwenrender] launching run {run_id}: city={city} lat={lat} lon={lon} zoom={zoom} "
          f"radius={radius} steps={steps} seed={seed} template={template} quadrant={quadrant} "
          f"border={border_width} desat={desat} noise={noise} gamma_crush={gamma_crush} "
          f"grid={grid} include_base={include_base} upload={upload} mask={mask_water_parks}", flush=True)
    res = render_compare.remote(
        run_id=run_id, city=city, lat=lat, lon=lon, zoom=zoom, radius=radius, seed=seed,
        steps=steps, include_base=include_base, upload=upload, prompt=prompt,
        lora_path=lora_path or DEFAULT_LORA, lora_weight=lora_weight, template=template,
        quadrant=quadrant, context_key=context_key, border_width=border_width,
        desat=desat, noise=noise, gamma_crush=gamma_crush, grid=grid,
        mask_water_parks=mask_water_parks,
    )
    files = res.get("files", {}) if isinstance(res, dict) else {}
    report = res.get("report", res) if isinstance(res, dict) else {"error": str(res)}
    out_dir = Path(__file__).resolve().parent / "out" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out_dir / name).write_bytes(data)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[qwenrender] wrote {len(files) + 1} files to {out_dir}", flush=True)
    brief = {k: report.get(k) for k in (
        "status", "error", "run_id", "city", "bucket", "template", "quadrant", "border_width",
        "desat", "noise", "gamma_crush", "grid", "grid_bounds", "mode", "model", "grid_windows",
        "prompt", "lora_path", "lora_weight", "steps", "seed", "center_tile", "pipe_load_s", "base_s",
        "lora_s", "peak_gb", "volume_dir", "r2_prefix", "r2_uploaded", "r2_error", "render_s")}
    print("[qwenrender] summary:", json.dumps(brief)[:2500], flush=True)
    for kind in KINDS:
        m = (report.get("metrics") or {}).get(kind, {})
        print(f"[qwenrender] {kind} metrics:", json.dumps(m)[:2000], flush=True)
    if report.get("status") != "done":
        raise SystemExit(1)
