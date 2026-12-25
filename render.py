"""Render isometric comparisons for a city with the fine-tuned Qwen-Image-2.1 LoRA.

Two R2 (bucket "globe") PMTiles inputs are compared for the same lat/lon block:
  data/<city>-2d/<city>-proxyinput.pmtiles   flat orthographic z15 basemap
  data/<city>-2d/<city>-whitebox.pmtiles     axonometric iso3d whitebox built from proxyinput

For each input the remote H100 function generates a base (no LoRA) image and a LoRA image
(default LoRA: Qwen-Image-2.1 omni_v04 r32/1024 checkpoint-435 on the "qwen-lora-out" volume),
writes PNGs + report.json to /out/qwenrender/<run_id>/ on that volume, optionally uploads them
to R2 under qwenrender/<city>/<run_id>/, and returns the files to this local entrypoint which
writes them to ./out/<run_id>/.

Examples:
    python -m modal run render.py
    python -m modal run render.py --city newyork --steps 40 --seed 42
    python -m modal run render.py --no-include-base --no-upload --prompt "Make this an isometric pixel art city block"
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
DEFAULT_PROMPT = (
    "Fill in the outlined section with the missing pixels corresponding to the "
    "<isometric nyc pixel art> style, removing the border and exactly following "
    "the shape/style/structure of the surrounding image (if present)."
)
KINDS = ("proxyinput", "whitebox")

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


def _img_stats(arr):
    """arr: float32 HxWx3 in 0..255."""
    import numpy as np

    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return {
        "mean_rgb": [round(float(arr[..., i].mean()), 1) for i in range(3)],
        "mean_sat": round(float(sat.mean()), 4),
        "mean_val": round(float(mx.mean() / 255.0), 4),
        "frac_dark": round(float((mx < 40).mean()), 4),
    }


@app.function(
    image=image,
    gpu=GPU,
    timeout=1800,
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
):
    report: dict = {"app": APP_NAME, "run_id": run_id, "city": city, "lat": lat, "lon": lon,
                    "zoom": zoom, "radius": radius, "tile_size": tile_size, "size": size,
                    "seed": seed, "steps": steps, "include_base": bool(include_base),
                    "lora_path": lora_path, "lora_weight": float(lora_weight)}
    files: dict[str, bytes] = {}
    t_start = time.time()
    try:
        import numpy as np
        import torch
        from PIL import Image, ImageDraw
        from diffusers import QwenImage21Pipeline

        sys.path.insert(0, "/root")
        from pmtiles_r2 import R2Pmtiles, stitch_tile_block

        if not run_id:
            run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{city}"
            report["run_id"] = run_id
        bucket = bucket or os.environ.get("R2_BUCKET", "globe") or "globe"
        report["bucket"] = bucket
        prompt_text = (prompt or "").strip() or DEFAULT_PROMPT
        report["prompt"] = prompt_text
        report["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        if not Path(lora_path).is_file():
            raise FileNotFoundError(f"LoRA weights not found on volume: {lora_path}")

        # ---- inputs from R2 PMTiles ------------------------------------------------
        s3 = _r2_client()
        inputs: dict = {}
        report["inputs"] = {}
        for kind in KINDS:
            key = f"data/{city}-2d/{city}-{kind}.pmtiles"
            t0 = time.time()
            arc = R2Pmtiles(s3, bucket, key)
            block, info = stitch_tile_block(arc, lat=lat, lon=lon, zoom=zoom, radius=radius,
                                            tile_size=tile_size)
            img = block.resize((size, size), Image.LANCZOS).convert("RGB")
            inputs[kind] = img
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

        outputs: dict = {kind: {"input": inputs[kind]} for kind in KINDS}
        if include_base:
            t0 = time.time()
            for kind in KINDS:
                outputs[kind]["base"] = _gen(inputs[kind])
                print(f"[qwenrender] base {kind} done at {time.time() - t0:.1f}s", flush=True)
            report["base_s"] = round(time.time() - t0, 1)

        pipe.load_lora_weights(lora_path, adapter_name="isometric")
        pipe.set_adapters(["isometric"], adapter_weights=[float(lora_weight)])
        t0 = time.time()
        for kind in KINDS:
            outputs[kind]["lora"] = _gen(inputs[kind])
            print(f"[qwenrender] lora {kind} done at {time.time() - t0:.1f}s", flush=True)
        report["lora_s"] = round(time.time() - t0, 1)
        torch.cuda.synchronize()
        report["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)

        # ---- metrics --------------------------------------------------------------
        cols = ["input"]
        if include_base and outputs[KINDS[0]].get("base") is not None:
            cols += ["base"]
        cols += ["lora"]
        report["cols"] = cols
        report["metrics"] = {}
        for kind in KINDS:
            arrs = {name: np.asarray(outputs[kind][name], dtype=np.float32) for name in cols}
            stat = {name: _img_stats(arrs[name]) for name in cols}
            for name in cols:
                if name == "input":
                    continue
                diff = np.abs(arrs[name] - arrs["input"])
                stat[name]["mae_vs_input"] = round(float(diff.mean()), 2)
                stat[name]["changed_frac_vs_input"] = round(float((diff.max(axis=2) > 16).mean()), 4)
                if "base" in arrs and name != "base":
                    stat[name]["mae_vs_base"] = round(float(np.abs(arrs[name] - arrs["base"]).mean()), 2)
            report["metrics"][kind] = stat
        lo = np.asarray(outputs[KINDS[1]]["lora"], dtype=np.float32)
        pr = np.asarray(outputs[KINDS[0]]["lora"], dtype=np.float32)
        report["lora_whitebox_vs_proxyinput_mae"] = round(float(np.abs(lo - pr).mean()), 2)

        # ---- grid + files ----------------------------------------------------------
        tile, lab = 512, 28
        sheet = Image.new("RGB", (tile * len(cols), (tile + lab) * len(KINDS)), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        for r_i, kind in enumerate(KINDS):
            y = r_i * (tile + lab)
            for c_i, cname in enumerate(cols):
                x = c_i * tile
                draw.text((x + 8, y + 8), f"{kind} | {cname}", fill=(240, 240, 240))
                im = outputs[kind][cname]
                sheet.paste(im.resize((tile, tile), Image.LANCZOS) if im.size != (tile, tile) else im,
                            (x, y + lab))

        for kind in KINDS:
            for name in cols:
                bio = io.BytesIO()
                outputs[kind][name].save(bio, format="PNG")
                files[f"{kind}__{name}.png"] = bio.getvalue()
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
):
    if not run_id:
        run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{city}"
    print(f"[qwenrender] launching run {run_id}: city={city} lat={lat} lon={lon} zoom={zoom} "
          f"radius={radius} steps={steps} seed={seed} include_base={include_base} upload={upload}",
          flush=True)
    res = render_compare.remote(
        run_id=run_id, city=city, lat=lat, lon=lon, zoom=zoom, radius=radius, seed=seed,
        steps=steps, include_base=include_base, upload=upload, prompt=prompt,
        lora_path=lora_path or DEFAULT_LORA, lora_weight=lora_weight,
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
        "status", "error", "run_id", "city", "bucket", "prompt", "lora_path", "lora_weight",
        "steps", "seed", "pipe_load_s", "base_s", "lora_s", "peak_gb", "volume_dir", "r2_prefix",
        "r2_uploaded", "r2_error", "render_s")}
    print("[qwenrender] summary:", json.dumps(brief)[:2500], flush=True)
    for kind in KINDS:
        m = (report.get("metrics") or {}).get(kind, {})
        print(f"[qwenrender] {kind} metrics:", json.dumps(m)[:1200], flush=True)
    if report.get("status") != "done":
        raise SystemExit(1)
